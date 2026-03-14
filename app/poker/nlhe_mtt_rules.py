"""No-Limit Texas Hold'em MTT rules/state validation layer.

This layer is intentionally conservative:
- consumes already assembled canonical events
- validates transitions and tags impossible/suspicious states
- does not rewrite extraction output
- supports only narrow, explicitly safe interpretation
"""

from __future__ import annotations

from copy import deepcopy
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


STREET_SEQUENCE = ["preflop", "flop", "turn", "river", "showdown", "hand_end"]
STREET_RANK = {"preflop": 0, "flop": 1, "turn": 2, "river": 3, "showdown": 4, "hand_end": 5}
BETTING_STREETS = {"preflop", "flop", "turn", "river"}
FORCED_BET_EVENT_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind"}
ACTION_EVENT_TYPES = {"folds", "checks", "calls", "bets", "raises_to", "all_in"}
STREET_MARKERS = {"street_flop": "flop", "street_turn": "turn", "street_river": "river"}
WIN_EVENT_TYPES = {"wins_main_pot", "wins_side_pot"}

MODEL_EVENT_ALIASES = {
    "posts_ante": "posts_ante",
    "posts_small_blind": "posts_small_blind",
    "posts_big_blind": "posts_big_blind",
    "folds": "folds",
    "checks": "checks",
    "calls": "calls",
    "bets": "bets",
    "raises_to": "raises_to",
    "all_in": "all_in",
    "is_all_in": "all_in",
    "uncalled_bet_returned": "uncalled_bet_returned",
    "wins_main_pot": "wins_main_pot",
    "wins_side_pot": "wins_side_pot",
    "collected_main_pot": "wins_main_pot",
    "collected_main_pot_with_hand": "wins_main_pot",
    "collected_side_pot": "wins_side_pot",
    "street_flop": "street_flop",
    "street_turn": "street_turn",
    "street_river": "street_river",
    "shows": "showdown_marker",
    "shows_hand": "showdown_marker",
    "doesnt_show_hand": "showdown_marker",
    "hand_closed": "hand_closed",
}

EVENT_MAPPING_DESCRIPTION = {
    "posts_ante": "forced_bet_stage_only_no_regular_betting_open",
    "posts_small_blind": "forced_bet_commitment_update",
    "posts_big_blind": "forced_bet_setup_complete_preflop_call_target",
    "folds": "remove_actor_from_players_in_hand_and_pending_action",
    "checks": "allowed_only_when_no_open_bet_or_bb_option_path",
    "calls": "allowed_only_when_open_bet_exists",
    "bets": "opens_betting_sets_current_highest_bet_and_last_aggressor",
    "raises_to": "requires_open_bet_updates_highest_bet_and_response_cycle",
    "all_in": "supports_open_shove_call_all_in_raise_all_in_paths",
    "uncalled_bet_returned": "resolves_uncovered_tail_of_last_aggression",
    "wins_main_pot": "closes_hand_lifecycle_marks_hand_end",
    "wins_side_pot": "marks_side_pot_resolution_and_hand_tail",
    "street_flop": "preflop_to_flop_and_reset_street_round_state",
    "street_turn": "flop_to_turn_and_reset_street_round_state",
    "street_river": "turn_to_river_and_reset_street_round_state",
    "showdown_marker": "future_showdown_resolution_marker_without_forcing_parser_changes",
}

ALLOWED_TRANSITION_CATALOG = [
    "posts_ante_to_posts_small_blind_to_posts_big_blind_to_preflop_actions",
    "preflop_to_street_flop_to_flop_actions",
    "flop_to_street_turn_to_turn_actions",
    "turn_to_street_river_to_river_actions",
    "aggression_to_folds_to_uncalled_bet_returned_to_wins_main_pot_to_hand_end",
    "all_players_checked_or_called_to_next_street",
    "all_in_branch_to_reduced_or_no_action_to_runout_to_showdown_or_hand_end",
]

IMPOSSIBLE_TRANSITION_CATALOG = [
    "street_turn_before_street_flop",
    "street_river_before_street_turn",
    "check_with_open_bet",
    "call_without_open_bet",
    "bet_after_bet_already_open_on_street",
    "raise_to_without_open_bet",
    "action_after_hand_closed",
    "street_marker_after_hand_close",
    "street_marker_attempts_implicit_new_hand_without_boundary",
    "duplicate_street_marker_on_current_street",
    "uncalled_bet_returned_without_uncovered_aggression",
    "wins_main_pot_before_reasonable_betting_conflict_resolution",
    "impossible_street_jump",
    "multiple_conflicting_street_transitions_in_one_hand",
    "action_from_folded_player",
    "action_from_all_in_player_without_legal_path",
    "all_in_without_amount_on_postflop",
    "wins_main_pot_after_hand_closed",
]

FORENSIC_FLAG_CATALOG = [
    "missing_response_to_raise_before_next_street",
    "unexpected_street_jump",
    "duplicate_street_marker_on_same_street",
    "duplicate_street_marker_alias_drift_same_street",
    "stale_or_replay_street_marker_from_previous_street",
    "check_with_open_bet",
    "call_without_open_bet",
    "bet_after_bet_already_open_on_street",
    "raise_to_without_open_bet",
    "action_after_closed_hand",
    "actor_drift",
    "unresolved_pending_action_order",
    "suspicious_merge_line_with_multiple_actions_in_one_ocr_line",
    "impossible_reopen_after_short_all_in",
    "orphan_aggression_without_matching_resolution",
    "pot_resolution_inconsistency",
    "action_from_all_in_player_without_legal_path",
    "all_in_without_amount_on_postflop",
    "tail_or_replay_street_marker_near_next_hand_boundary",
    "tail_or_replay_marker_after_hand_close",
    "low_confidence_street_detection_from_ocr_hint_only",
    "duplicate_winner_event_snapshot",
    "uncalled_return_without_aggression_context",
    "winner_after_hand_close",
]

FULL_POKER_MODEL_EVENT_TYPES = [
    "posts_ante",
    "posts_small_blind",
    "posts_big_blind",
    "folds",
    "checks",
    "calls",
    "bets",
    "raises_to",
    "all_in",
    "uncalled_bet_returned",
    "wins_main_pot",
    "wins_side_pot",
    "street_flop",
    "street_turn",
    "street_river",
    "showdown_marker",
    "hand_opened",
    "hand_closed",
    "showdown_reached",
    "main_pot_only",
    "side_pot_possible",
    "pending_winner_resolution",
    "winner_resolution_seen",
    "uncalled_return_expected_possible",
    "main_pot_awarded",
]


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _event_type(event: Dict[str, Any]) -> str:
    return str(event.get("event_type") or "").strip().lower()


def _street_rank(street: str) -> int:
    return int(STREET_RANK.get(str(street or "").strip().lower(), -1))


def _event_actor(event: Dict[str, Any]) -> Optional[str]:
    actor = str(event.get("actor") or "").strip()
    if actor:
        return actor
    actor_raw = str(event.get("actor_raw") or "").strip()
    return actor_raw or None


def _event_actor_is_resolved(event: Dict[str, Any]) -> bool:
    actor = str(event.get("actor") or "").strip()
    if not actor:
        return False
    marker = event.get("actor_resolved")
    if marker is None:
        return True
    return bool(marker)


def _has_reliable_actor_context(state: Dict[str, Any]) -> bool:
    if bool(state.get("players_in_hand")):
        return True
    return int(state.get("_resolved_actor_action_events") or 0) > 0


def _should_suppress_weak_unresolved_actor_conflict(*, state: Dict[str, Any], actor_resolved: bool) -> bool:
    if actor_resolved:
        return False
    return not _has_reliable_actor_context(state)


def _event_source(event: Dict[str, Any]) -> Dict[str, Any]:
    src = event.get("source")
    if isinstance(src, dict):
        return src
    return {}


def _pot_resolution_signature(*, model_event_type: str, actor: Optional[str], amount: Optional[int], context: Dict[str, Any]) -> str:
    line_hash = str(context.get("line_hash") or "").strip().lower()
    if line_hash:
        return f"{model_event_type}:{line_hash}"
    normalized = str(context.get("normalized_line") or "").strip().lower()
    if normalized:
        return f"{model_event_type}:{normalized}"
    actor_key = str(actor or "").strip().lower() or "na"
    amount_key = str(int(amount)) if amount is not None else "na"
    event_idx = _safe_int(context.get("event_index"))
    if event_idx is not None:
        return f"{model_event_type}:{actor_key}:{amount_key}:idx:{int(event_idx)}"
    return f"{model_event_type}:{actor_key}:{amount_key}"


def _marker_signature_from_context(context: Dict[str, Any]) -> str:
    line_hash = str(context.get("line_hash") or "").strip()
    if line_hash:
        return line_hash
    normalized_line = str(context.get("normalized_line") or "").strip().lower()
    if normalized_line:
        return normalized_line
    event_index = _safe_int(context.get("event_index"))
    if event_index is not None:
        return f"idx:{int(event_index)}"
    return ""


def _event_index_for_sort(event: Dict[str, Any], fallback: int) -> Tuple[int, int]:
    src = _event_source(event)
    idx = _safe_int(src.get("event_index"))
    return (int(idx) if idx is not None else 10**9, int(fallback))


def _amount_is_near_same(current: Optional[int], previous: Optional[int]) -> bool:
    if current is None or previous is None:
        return current is None and previous is None
    cur = int(current)
    prev = int(previous)
    if cur == prev:
        return True
    diff = abs(cur - prev)
    base = max(abs(cur), abs(prev), 1)
    return diff <= 2 or (float(diff) / float(base)) <= 0.03


def _marker_is_replay_tail_candidate(
    *,
    state: Dict[str, Any],
    target_street: str,
    event_index: Optional[int],
    force_replay_context: bool = False,
) -> bool:
    last_transition_idx = _safe_int(state.get("_last_valid_street_transition_event_index"))
    last_anchor_idx = _safe_int(state.get("_last_strong_anchor_event_index"))
    street_actions = dict(state.get("_street_action_events_total_by_street") or {})
    stable_actions_on_target = int(street_actions.get(str(target_street or ""), 0) or 0)
    no_new_anchor_progress = bool(last_anchor_idx is None or (event_index is not None and int(last_anchor_idx) <= int(event_index)))
    weak_action_confirmation = stable_actions_on_target <= 1
    if force_replay_context:
        return bool(no_new_anchor_progress and weak_action_confirmation)
    if event_index is None or last_transition_idx is None:
        return False
    near_transition_tail = (int(event_index) - int(last_transition_idx)) <= 3
    return bool(near_transition_tail and no_new_anchor_progress and weak_action_confirmation)


def _is_replay_tail_aggression_noise(
    *,
    state: Dict[str, Any],
    close_event_index: Optional[int],
    close_reason: str,
) -> bool:
    candidate = dict(state.get("_replay_tail_aggression_candidate") or {})
    candidate_idx = _safe_int(candidate.get("event_index"))
    if not candidate or candidate_idx is None:
        return False

    max_idx = _safe_int(state.get("_max_event_index_seen"))
    last_street_transition_idx = _safe_int(state.get("_last_valid_street_transition_event_index"))
    last_anchor_idx = _safe_int(state.get("_last_strong_anchor_event_index"))

    near_tail = bool(candidate_idx is not None and max_idx is not None and (int(max_idx) - int(candidate_idx)) <= 3)
    if close_reason == "end_of_stream" and candidate_idx is not None and max_idx is not None:
        near_tail = bool((int(max_idx) - int(candidate_idx)) <= 3)
    elif close_event_index is not None and candidate_idx is not None:
        near_tail = near_tail and bool((int(close_event_index) - int(candidate_idx)) <= 3)

    no_new_street_transition = bool(
        last_street_transition_idx is None or (candidate_idx is not None and int(last_street_transition_idx) <= int(candidate_idx))
    )
    no_new_strong_anchor = bool(last_anchor_idx is None or (candidate_idx is not None and int(last_anchor_idx) <= int(candidate_idx)))
    return bool(near_tail and no_new_street_transition and no_new_strong_anchor)


def _should_suppress_after_close_marker_replay_chain(
    *,
    hand: Dict[str, Any],
    state: Dict[str, Any],
    replay_row: Dict[str, Any],
    close_event_index: Optional[int],
    close_reason: str,
    after_close_chain_size: int,
) -> bool:
    if str(replay_row.get("code") or "") != "street_marker_after_hand_close":
        return False
    if after_close_chain_size < 2:
        return False
    if close_reason not in {"next_hand_start", "closed_by_next_ante_cycle", "end_of_stream"}:
        return False
    if not bool((hand.get("lifecycle") or {}).get("showdown_or_result_seen")):
        return False
    if bool(replay_row.get("progression_applied")):
        return False

    event = dict(replay_row.get("event") or {})
    source = _event_source(event)
    event_index = _safe_int(source.get("event_index"))
    if event_index is None:
        return False
    if close_event_index is not None:
        if int(event_index) >= int(close_event_index):
            return False
        if (int(close_event_index) - int(event_index)) > 8:
            return False
    max_idx = _safe_int(state.get("_max_event_index_seen"))
    if max_idx is not None and (int(max_idx) - int(event_index)) > 12:
        return False

    current_street = str(replay_row.get("current_street") or state.get("current_street") or "").strip().lower()
    target_street = str(replay_row.get("target_street") or "").strip().lower()
    if target_street and current_street and _street_rank(target_street) > _street_rank(current_street):
        return False
    last_street_transition_idx = _safe_int(state.get("_last_valid_street_transition_event_index"))
    if last_street_transition_idx is not None and int(last_street_transition_idx) > int(event_index):
        return False
    return True


def _suppressible_duplicate_marker_conflict_event_indices(state: Dict[str, Any]) -> Set[int]:
    transitions = list(state.get("_street_marker_transition_history") or [])
    conflicts = list(state.get("_street_marker_conflicts") or [])
    if not transitions or not conflicts:
        return set()

    normalized_transitions: List[Tuple[int, str]] = []
    for row in transitions:
        if not isinstance(row, dict):
            continue
        t_idx = _safe_int(row.get("event_index"))
        t_to = str(row.get("to_street") or "").strip().lower()
        if t_idx is None or not t_to:
            continue
        normalized_transitions.append((int(t_idx), t_to))
    if not normalized_transitions:
        return set()

    out: Set[int] = set()
    for row in conflicts:
        if not isinstance(row, dict):
            continue
        if str(row.get("kind") or "") != "duplicate_same_street":
            continue
        from_street = str(row.get("from_street") or "").strip().lower()
        to_street = str(row.get("to_street") or "").strip().lower()
        if not to_street or from_street != to_street:
            continue
        event_idx = _safe_int(row.get("event_index"))
        if event_idx is None:
            continue

        last_same_transition_idx: Optional[int] = None
        for t_idx, t_to in normalized_transitions:
            if t_idx > int(event_idx) or t_to != to_street:
                continue
            if last_same_transition_idx is None or int(t_idx) > int(last_same_transition_idx):
                last_same_transition_idx = int(t_idx)
        if last_same_transition_idx is None:
            continue
        if (int(event_idx) - int(last_same_transition_idx)) > 3:
            continue

        trajectory_changed = False
        for t_idx, t_to in normalized_transitions:
            if not (int(last_same_transition_idx) < int(t_idx) <= int(event_idx)):
                continue
            if t_to != to_street:
                trajectory_changed = True
                break
        if trajectory_changed:
            continue

        out.add(int(event_idx))
    return out


def _ordered_hand_events(hand: Dict[str, Any]) -> List[Dict[str, Any]]:
    hh_rows = list(hand.get("hh_like_canonical_order") or [])
    from_hh: List[Dict[str, Any]] = []
    for row in hh_rows:
        if not isinstance(row, dict):
            continue
        event = row.get("event")
        if not isinstance(event, dict):
            continue
        event_copy = dict(event)
        event_copy["_rules_section"] = str(row.get("section") or "")
        from_hh.append(event_copy)
    if from_hh:
        return from_hh

    fallback: List[Dict[str, Any]] = []
    collections = [
        hand.get("forced_bets") or [],
        hand.get("preflop_events") or [],
        [hand.get("flop_marker")] if isinstance(hand.get("flop_marker"), dict) else [],
        hand.get("flop_events") or [],
        [hand.get("turn_marker")] if isinstance(hand.get("turn_marker"), dict) else [],
        hand.get("turn_events") or [],
        [hand.get("river_marker")] if isinstance(hand.get("river_marker"), dict) else [],
        hand.get("river_events") or [],
        hand.get("showdown_events") or [],
        hand.get("uncalled_bet_returned_events") or [],
        hand.get("winner_events") or [],
    ]
    pos = 0
    for collection in collections:
        for item in collection:
            if not isinstance(item, dict):
                continue
            row = dict(item)
            row["_fallback_pos"] = int(pos)
            fallback.append(row)
            pos += 1
    fallback.sort(key=lambda ev: _event_index_for_sort(ev, int(ev.get("_fallback_pos", 0) or 0)))
    return fallback


def _empty_state(players: Iterable[str]) -> Dict[str, Any]:
    base_players = {str(p).strip() for p in players if str(p).strip()}
    return {
        "current_street": "preflop",
        "hand_is_open": True,
        "hand_is_closed": False,
        "showdown_reached": False,
        "bet_open": False,
        "current_highest_bet": 0,
        "last_full_raise_size": None,
        "last_aggressor": None,
        "players_in_hand": set(base_players),
        "players_folded": set(),
        "players_all_in": set(),
        "all_in_seen_on_street": False,
        "pending_all_in_resolution": False,
        "pending_winner_resolution": False,
        "winner_resolution_seen": False,
        "players_pending_action": set(base_players),
        "street_closed": False,
        "side_pot_possible": False,
        "pending_uncalled_return_possible": False,
        "uncalled_return_expected_possible": False,
        "main_pot_awarded": False,
        "_forced_setup": {"sb_seen": False, "bb_seen": False, "ante_seen": False, "completed": False},
        "_bb_actor": None,
        "_bb_amount": None,
        "_street_commitments": {},
        "_players_acted_this_street": set(),
        "_short_all_in_reopen_blocked": set(),
        "_resolved_actor_action_events": 0,
        "_unresolved_actor_action_events": 0,
        "_unresolved_aggression": False,
        "_unresolved_aggression_is_weak": False,
        "_pending_uncalled_from_weak_aggression": False,
        "_pending_winner_resolution_is_weak": False,
        "_preflop_raise_seen": False,
        "_winner_seen": False,
        "_side_winner_seen": False,
        "_street_marker_last_signature_by_street": {},
        "_street_marker_transition_history": [],
        "_street_marker_conflicts": [],
        "_winner_event_signatures": set(),
        "_winner_event_contexts": [],
        "_aggression_history": [],
        "_replay_tail_aggression_candidate": None,
        "_last_valid_street_transition_event_index": None,
        "_last_strong_anchor_event_index": None,
        "_max_event_index_seen": None,
        "_street_action_events_total_by_street": {},
        "_lifecycle_markers": {
            "hand_opened": True,
            "hand_closed": False,
            "showdown_reached": False,
            "main_pot_only": False,
            "side_pot_possible": False,
            "winner_resolution_seen": False,
        },
    }


def _active_not_all_in(state: Dict[str, Any]) -> Set[str]:
    return set(state["players_in_hand"]) - set(state["players_folded"]) - set(state["players_all_in"])


def _reset_for_new_street(state: Dict[str, Any], street: str) -> None:
    state["current_street"] = str(street)
    state["bet_open"] = False
    state["current_highest_bet"] = 0
    state["last_full_raise_size"] = None
    state["last_aggressor"] = None
    state["players_pending_action"] = set(_active_not_all_in(state))
    state["all_in_seen_on_street"] = False
    state["pending_all_in_resolution"] = False
    state["pending_winner_resolution"] = False
    state["street_closed"] = False
    state["pending_uncalled_return_possible"] = False
    state["uncalled_return_expected_possible"] = False
    state["_street_commitments"] = {}
    state["_players_acted_this_street"] = set()
    state["_short_all_in_reopen_blocked"] = set()
    state["_unresolved_aggression"] = False
    state["_unresolved_aggression_is_weak"] = False
    state["_pending_uncalled_from_weak_aggression"] = False
    state["_pending_winner_resolution_is_weak"] = False


def _update_commitment(state: Dict[str, Any], actor: Optional[str], amount: Optional[int], model_event_type: str) -> int:
    if not actor:
        return 0
    commitments = state["_street_commitments"]
    current = int(commitments.get(actor, 0) or 0)
    if amount is None:
        return current
    val = int(amount)
    if model_event_type in {"raises_to", "all_in"} and val > current:
        commitments[actor] = val
        return int(val)
    commitments[actor] = int(current + max(0, val))
    return int(commitments[actor])


def _is_suspicious_merged_line(raw_line: str) -> bool:
    line = str(raw_line or "").strip().lower()
    if not line:
        return False
    if "|" in line and re.search(r"(fold|call|raise|check|bet|all[-\\s]?in|сбрас|уравн|повыш|чек|став)", line):
        return True
    action_hits = len(
        re.findall(
            r"(?:fold|call|raise|check|bet|all[-\\s]?in|uncalled|выигр|сбрас|уравн|повыш|чек|став|олл[-\\s]?ин)",
            line,
        )
    )
    return action_hits >= 2


class NlheMttRulesValidator:
    """State/validation layer for No-Limit Texas Hold'em MTT."""

    def __init__(self, *, max_seats: int = 8) -> None:
        self.max_seats = int(max_seats)
        self.project_assumptions = {
            "room": "PokerDom",
            "target_game": "No-Limit Texas Hold'em",
            "target_tournament_type": "MTT",
            "target_table_format": "8-max",
            "final_table_players": 8,
            "bubble_definition": "one_elimination_before_itm",
            "final_table_definition": "last_stage_until_champion",
        }

    def analyze_hand(self, hand: Dict[str, Any]) -> Dict[str, Any]:
        hand_copy = hand if isinstance(hand, dict) else {}
        lifecycle = dict(hand_copy.get("lifecycle") or {})
        close_event_index = _safe_int(lifecycle.get("close_event_index"))
        close_reason = str(lifecycle.get("closed_by") or "").strip().lower()
        known_players = self._known_players(hand_copy)
        state = _empty_state(known_players)
        events = _ordered_hand_events(hand_copy)

        allowed: List[Dict[str, Any]] = []
        impossible: List[Dict[str, Any]] = []
        suspicious: List[Dict[str, Any]] = []
        forensic_flags: List[Dict[str, Any]] = []
        penalties: List[Dict[str, Any]] = []
        seen_model_events: Set[str] = set()

        for pos, event in enumerate(events):
            raw_event_type = _event_type(event)
            model_event_type = MODEL_EVENT_ALIASES.get(raw_event_type)
            if not model_event_type:
                continue
            seen_model_events.add(model_event_type)
            actor = _event_actor(event)
            actor_resolved = _event_actor_is_resolved(event)
            amount = _safe_int(event.get("amount"))
            src = _event_source(event)
            event_idx = _safe_int(src.get("event_index"))
            context = {
                "event_index": int(event_idx) if event_idx is not None else int(pos),
                "event_type": raw_event_type,
                "model_event_type": model_event_type,
                "actor": actor,
                "street": str(event.get("street") or state["current_street"]),
                "line_hash": str(src.get("line_hash") or event.get("line_hash") or ""),
                "normalized_line": str(src.get("normalized_line") or event.get("normalized_line") or ""),
            }
            state["_max_event_index_seen"] = context["event_index"]

            if _is_suspicious_merged_line(src.get("raw_line") or ""):
                self._add_forensic_flag(
                    forensic_flags,
                    code="suspicious_merge_line_with_multiple_actions_in_one_ocr_line",
                    severity="suspicious",
                    context=context,
                    message="Potential OCR line merge with multiple actions detected.",
                )

            if model_event_type in STREET_MARKERS and str(event.get("street_hint_source") or "").strip():
                if float(event.get("parse_confidence") or 0.0) < 0.85:
                    self._add_forensic_flag(
                        forensic_flags,
                        code="low_confidence_street_detection_from_ocr_hint_only",
                        severity="suspicious",
                        context=context,
                        message="Street marker relied on OCR hint source with low confidence.",
                    )

            if state["hand_is_closed"] and model_event_type not in WIN_EVENT_TYPES:
                impossible_code = "street_marker_after_hand_close" if model_event_type in STREET_MARKERS else "action_after_hand_closed"
                impossible_message = (
                    "Street marker appears after hand was already closed."
                    if model_event_type in STREET_MARKERS
                    else "Event appears after hand was already closed."
                )
                self._add_impossible(
                    impossible,
                    code=impossible_code,
                    context=context,
                    message=impossible_message,
                )
                self._add_forensic_flag(
                    forensic_flags,
                    code="action_after_closed_hand",
                    severity="impossible",
                    context=context,
                    message="Action detected after closed hand lifecycle.",
                )
                if model_event_type in FORCED_BET_EVENT_TYPES or model_event_type in STREET_MARKERS:
                    self._add_forensic_flag(
                        forensic_flags,
                        code="tail_or_replay_marker_after_hand_close",
                        severity="suspicious",
                        context=context,
                        message="Tail/replay marker detected after hand close.",
                    )
                continue

            if model_event_type == "hand_closed":
                state["hand_is_closed"] = True
                state["hand_is_open"] = False
                state["street_closed"] = True
                state["winner_resolution_seen"] = True
                state["_lifecycle_markers"]["hand_closed"] = True
                state["_lifecycle_markers"]["winner_resolution_seen"] = True
                state["current_street"] = "hand_end"
                state["players_pending_action"] = set()
                state["pending_uncalled_return_possible"] = False
                state["uncalled_return_expected_possible"] = False
                state["pending_all_in_resolution"] = False
                state["pending_winner_resolution"] = False
                state["_pending_uncalled_from_weak_aggression"] = False
                state["_pending_winner_resolution_is_weak"] = False
                state["_unresolved_aggression_is_weak"] = False
                continue

            if (
                actor
                and actor_resolved
                and _has_reliable_actor_context(state)
                and actor not in state["players_in_hand"]
                and actor not in state["players_folded"]
                and actor not in state["players_all_in"]
            ):
                self._add_forensic_flag(
                    forensic_flags,
                    code="actor_drift",
                    severity="suspicious",
                    context=context,
                    message="Actor is outside known active hand roster.",
                )

            if actor and actor in state["players_folded"] and model_event_type in ACTION_EVENT_TYPES:
                self._add_impossible(
                    impossible,
                    code="action_from_folded_player",
                    context=context,
                    message="Folded player cannot perform further actions.",
                )
                continue

            if actor and actor in state["players_all_in"] and model_event_type in ACTION_EVENT_TYPES:
                self._add_impossible(
                    impossible,
                    code="action_from_all_in_player_without_legal_path",
                    context=context,
                    message="All-in player cannot continue acting.",
                )
                self._add_forensic_flag(
                    forensic_flags,
                    code="action_from_all_in_player_without_legal_path",
                    severity="impossible",
                    context=context,
                    message="Action observed from actor already marked all-in.",
                )
                continue

            if model_event_type in FORCED_BET_EVENT_TYPES:
                self._handle_forced_bet_event(state, model_event_type, actor, amount)
                self._add_allowed(
                    allowed,
                    code="posts_ante_to_posts_small_blind_to_posts_big_blind_to_preflop_actions",
                    context=context,
                )
                continue

            if model_event_type in STREET_MARKERS:
                self._handle_street_marker_event(
                    state,
                    model_event_type,
                    context=context,
                    allowed=allowed,
                    impossible=impossible,
                    suspicious=suspicious,
                    forensic_flags=forensic_flags,
                )
                continue

            if model_event_type == "showdown_marker":
                state["showdown_reached"] = True
                state["_lifecycle_markers"]["showdown_reached"] = True
                state["_last_strong_anchor_event_index"] = context["event_index"]
                continue

            if model_event_type in ACTION_EVENT_TYPES:
                self._handle_action_event(
                    state=state,
                    model_event_type=model_event_type,
                    actor=actor,
                    actor_resolved=actor_resolved,
                    amount=amount,
                    context=context,
                    allowed=allowed,
                    impossible=impossible,
                    suspicious=suspicious,
                    forensic_flags=forensic_flags,
                )
                continue

            if model_event_type == "uncalled_bet_returned":
                state["_last_strong_anchor_event_index"] = context["event_index"]
                if not (state["pending_uncalled_return_possible"] or state["_unresolved_aggression"]):
                    self._add_impossible(
                        impossible,
                        code="uncalled_bet_returned_without_uncovered_aggression",
                        context=context,
                        message="Uncalled return without unresolved aggression.",
                    )
                    self._add_forensic_flag(
                        forensic_flags,
                        code="uncalled_return_without_aggression_context",
                        severity="impossible",
                        context=context,
                        message="Uncalled-bet return has no aggression context.",
                    )
                else:
                    weak_pending = bool(state.get("_pending_uncalled_from_weak_aggression"))
                    state["pending_uncalled_return_possible"] = False
                    state["uncalled_return_expected_possible"] = False
                    state["_pending_uncalled_from_weak_aggression"] = False
                    state["_unresolved_aggression"] = False
                    state["_unresolved_aggression_is_weak"] = False
                    state["pending_all_in_resolution"] = False
                    state["pending_winner_resolution"] = True
                    state["_pending_winner_resolution_is_weak"] = weak_pending
                    self._add_allowed(
                        allowed,
                        code="aggression_to_folds_to_uncalled_bet_returned_to_wins_main_pot_to_hand_end",
                        context=context,
                    )
                continue

            if model_event_type in WIN_EVENT_TYPES:
                self._handle_win_event(
                    state=state,
                    model_event_type=model_event_type,
                    actor=actor,
                    amount=amount,
                    context=context,
                    allowed=allowed,
                    impossible=impossible,
                    suspicious=suspicious,
                    forensic_flags=forensic_flags,
                )
                continue

        self._apply_street_marker_replay_rows(
            hand=hand_copy,
            state=state,
            impossible=impossible,
            suspicious=suspicious,
            forensic_flags=forensic_flags,
        )

        self._finalize_state_checks(
            state=state,
            suspicious=suspicious,
            forensic_flags=forensic_flags,
            allowed=allowed,
            seen_model_events=seen_model_events,
            close_event_index=close_event_index,
            close_reason=close_reason,
            impossible=impossible,
        )

        penalties.extend({"reason": "impossible_transition", "weight": 0.18} for _ in impossible)
        penalties.extend({"reason": "suspicious_transition", "weight": 0.06} for _ in suspicious)
        penalties.extend({"reason": "forensic_flag", "weight": 0.04} for _ in forensic_flags if _.get("severity") != "impossible")
        confidence = self._build_confidence(penalties=penalties)

        return {
            "layer": "nlhe_mtt_rules_state_validator",
            "version": "1.1.0",
            "project_assumptions": deepcopy(self.project_assumptions),
            "model": {
                "streets": list(STREET_SEQUENCE),
                "forced_bets": sorted(FORCED_BET_EVENT_TYPES),
                "action_event_types": sorted(ACTION_EVENT_TYPES | {"uncalled_bet_returned"} | WIN_EVENT_TYPES | set(STREET_MARKERS.keys())),
                "lifecycle_markers": ["hand_opened", "hand_closed", "showdown_reached", "main_pot_only", "side_pot_possible", "winner_resolution_seen"],
            },
            "state_fields": [
                "current_street",
                "hand_is_open",
                "hand_is_closed",
                "showdown_reached",
                "bet_open",
                "current_highest_bet",
                "last_full_raise_size",
                "last_aggressor",
                "players_in_hand",
                "players_folded",
                "players_all_in",
                "all_in_seen_on_street",
                "pending_all_in_resolution",
                "pending_winner_resolution",
                "winner_resolution_seen",
                "players_pending_action",
                "street_closed",
                "side_pot_possible",
                "pending_uncalled_return_possible",
                "uncalled_return_expected_possible",
                "main_pot_awarded",
            ],
            "event_mapping": self._build_event_mapping(),
            "transitions": {
                "allowed_catalog": list(ALLOWED_TRANSITION_CATALOG),
                "impossible_catalog": list(IMPOSSIBLE_TRANSITION_CATALOG),
                "allowed_observed": allowed,
                "impossible_observed": impossible,
                "suspicious_observed": suspicious,
            },
            "forensic_flags_catalog": list(FORENSIC_FLAG_CATALOG),
            "forensic_flags": forensic_flags,
            "confidence": confidence,
            "gap_analysis": self._build_gap_analysis(seen_model_events=seen_model_events),
            "final_state": self._public_state(state),
            "summary": {
                "events_analyzed": int(len(events)),
                "impossible_count": int(len(impossible)),
                "suspicious_count": int(len(suspicious)),
                "forensic_flags_count": int(len(forensic_flags)),
                "safe_repair_applied": [],
                "safe_repair_policy": "validation_first_no_aggressive_repair",
            },
        }

    def _known_players(self, hand: Dict[str, Any]) -> Set[str]:
        players: Set[str] = set()
        for name in list(hand.get("active_players_at_hand_start") or []):
            if str(name).strip():
                players.add(str(name).strip())
        seat_map = dict(hand.get("seat_map") or {})
        for name in seat_map.values():
            if str(name).strip():
                players.add(str(name).strip())
        if not players:
            for key in ("players_in_hand", "players"):
                for name in list(hand.get(key) or []):
                    if str(name).strip():
                        players.add(str(name).strip())
        return players

    def _handle_forced_bet_event(
        self,
        state: Dict[str, Any],
        model_event_type: str,
        actor: Optional[str],
        amount: Optional[int],
    ) -> None:
        forced = state["_forced_setup"]
        if model_event_type == "posts_ante":
            forced["ante_seen"] = True
            if actor:
                _update_commitment(state, actor, amount, "posts_ante")
            return

        if model_event_type == "posts_small_blind":
            forced["sb_seen"] = True
            if actor:
                _update_commitment(state, actor, amount, "posts_small_blind")
            return

        if model_event_type == "posts_big_blind":
            forced["bb_seen"] = True
            forced["completed"] = True
            state["_bb_actor"] = actor
            state["_bb_amount"] = int(amount) if amount is not None else None
            if actor:
                _update_commitment(state, actor, amount, "posts_big_blind")
                state["last_aggressor"] = actor
            if amount is not None and int(amount) > 0:
                state["bet_open"] = True
                state["current_highest_bet"] = int(amount)
                state["last_full_raise_size"] = int(amount)
            state["players_pending_action"] = set(_active_not_all_in(state))
            if actor:
                state["players_pending_action"].discard(actor)
                state["_players_acted_this_street"].add(actor)

    def _handle_street_marker_event(
        self,
        state: Dict[str, Any],
        model_event_type: str,
        *,
        context: Dict[str, Any],
        allowed: List[Dict[str, Any]],
        impossible: List[Dict[str, Any]],
        suspicious: List[Dict[str, Any]],
        forensic_flags: List[Dict[str, Any]],
    ) -> None:
        current = str(state["current_street"])
        target = STREET_MARKERS[model_event_type]
        marker_signature = _marker_signature_from_context(context)
        last_signature = str((state.get("_street_marker_last_signature_by_street") or {}).get(target) or "")
        expected = None
        if current == "preflop":
            expected = "flop"
        elif current == "flop":
            expected = "turn"
        elif current == "turn":
            expected = "river"

        if current == target:
            is_replay_tail = _marker_is_replay_tail_candidate(
                state=state,
                target_street=target,
                event_index=_safe_int(context.get("event_index")),
            )
            if is_replay_tail:
                return
            self._add_suspicious(
                suspicious,
                code="duplicate_street_marker_on_current_street",
                context=context,
                message="Repeated street marker for current street.",
            )
            self._add_forensic_flag(
                forensic_flags,
                code="duplicate_street_marker_on_same_street",
                severity="suspicious",
                context=context,
                message="Duplicate street marker on same street.",
            )
            if marker_signature and last_signature and marker_signature != last_signature:
                self._add_forensic_flag(
                    forensic_flags,
                    code="duplicate_street_marker_alias_drift_same_street",
                    severity="suspicious",
                    context=context,
                    message="Duplicate street marker on same street with alias-drift OCR signature.",
                )
            state["_street_marker_conflicts"].append(
                {
                    "kind": "duplicate_same_street",
                    "event_index": context.get("event_index"),
                    "from_street": current,
                    "to_street": target,
                    "signature": marker_signature or None,
                }
            )
            return

        if expected != target:
            if target == "turn" and current == "preflop":
                code = "street_turn_before_street_flop"
            elif target == "river" and current in {"preflop", "flop"}:
                code = "street_river_before_street_turn"
            else:
                code = "impossible_street_jump"
            self._add_impossible(
                impossible,
                code=code,
                context=context,
                message=f"Street jump from {current} to {target}.",
            )
            if _street_rank(target) < _street_rank(current):
                self._add_forensic_flag(
                    forensic_flags,
                    code="stale_or_replay_street_marker_from_previous_street",
                    severity="suspicious",
                    context=context,
                    message=f"Stale/replay marker from previous street ({target}) while current street is {current}.",
                )
            self._add_forensic_flag(
                forensic_flags,
                code="unexpected_street_jump",
                severity="suspicious",
                context=context,
                message=f"Unexpected street jump from {current} to {target}.",
            )
            state["_street_marker_conflicts"].append(
                {
                    "kind": "unexpected_jump",
                    "event_index": context.get("event_index"),
                    "from_street": current,
                    "to_street": target,
                    "signature": marker_signature or None,
                }
            )
            return

        suppress_weak_missing_response = bool(
            state["_unresolved_aggression"]
            and state.get("_unresolved_aggression_is_weak")
            and not _has_reliable_actor_context(state)
        )
        if state["_unresolved_aggression"] and not suppress_weak_missing_response:
            self._add_suspicious(
                suspicious,
                code="missing_response_to_raise_before_next_street",
                context=context,
                message="Street advanced with unresolved aggression response cycle.",
            )
            self._add_forensic_flag(
                forensic_flags,
                code="missing_response_to_raise_before_next_street",
                severity="suspicious",
                context=context,
                message="Street transition before raise response completed.",
            )

        if state["players_pending_action"]:
            self._add_forensic_flag(
                forensic_flags,
                code="unresolved_pending_action_order",
                severity="suspicious",
                context=context,
                message="Street moved while pending action list was non-empty.",
            )

        state["street_closed"] = True
        _reset_for_new_street(state, target)
        state["_street_marker_last_signature_by_street"][target] = marker_signature
        state["_last_valid_street_transition_event_index"] = context.get("event_index")
        state["_street_marker_transition_history"].append(
            {
                "event_index": context.get("event_index"),
                "from_street": current,
                "to_street": target,
                "signature": marker_signature or None,
            }
        )

        if current == "preflop" and target == "flop":
            self._add_allowed(allowed, "preflop_to_street_flop_to_flop_actions", context=context)
        elif current == "flop" and target == "turn":
            self._add_allowed(allowed, "flop_to_street_turn_to_turn_actions", context=context)
        elif current == "turn" and target == "river":
            self._add_allowed(allowed, "turn_to_street_river_to_river_actions", context=context)

    def _apply_street_marker_replay_rows(
        self,
        *,
        hand: Dict[str, Any],
        state: Dict[str, Any],
        impossible: List[Dict[str, Any]],
        suspicious: List[Dict[str, Any]],
        forensic_flags: List[Dict[str, Any]],
    ) -> None:
        replay_rows = list(hand.get("street_marker_replays") or [])
        lifecycle = dict(hand.get("lifecycle") or {})
        close_event_index = _safe_int(lifecycle.get("close_event_index"))
        close_reason = str(lifecycle.get("closed_by") or "").strip().lower()
        after_close_chain_size = sum(
            1 for row in replay_rows if isinstance(row, dict) and str(row.get("code") or "") == "street_marker_after_hand_close"
        )
        for row in replay_rows:
            if not isinstance(row, dict):
                continue
            event = dict(row.get("event") or {})
            source = _event_source(event)
            raw_event_type = _event_type(event)
            model_event_type = MODEL_EVENT_ALIASES.get(raw_event_type)
            target_street = str(row.get("target_street") or STREET_MARKERS.get(model_event_type or "", "") or "")
            current_street = str(row.get("current_street") or state.get("current_street") or "")
            if not target_street:
                continue
            context = {
                "event_index": _safe_int(source.get("event_index")),
                "event_type": raw_event_type or "street_marker_replay",
                "model_event_type": model_event_type or "street_marker_replay",
                "actor": None,
                "street": target_street,
                "line_hash": str(source.get("line_hash") or ""),
                "normalized_line": str(source.get("normalized_line") or ""),
            }
            code = str(row.get("code") or "duplicate_street_marker_on_current_street")
            alias_drift = bool(row.get("alias_drift_suspected"))

            if code == "duplicate_street_marker_on_current_street":
                is_replay_tail = _marker_is_replay_tail_candidate(
                    state=state,
                    target_street=target_street,
                    event_index=_safe_int(context.get("event_index")),
                    force_replay_context=True,
                )
                if is_replay_tail:
                    continue
                self._add_suspicious(
                    suspicious,
                    code="duplicate_street_marker_on_current_street",
                    context=context,
                    message=f"Repeated street marker replay ({target_street}) did not change progression.",
                )
                self._add_forensic_flag(
                    forensic_flags,
                    code="duplicate_street_marker_on_same_street",
                    severity="suspicious",
                    context=context,
                    message=f"Duplicate street marker replay on {target_street}.",
                )
                if alias_drift:
                    self._add_forensic_flag(
                        forensic_flags,
                        code="duplicate_street_marker_alias_drift_same_street",
                        severity="suspicious",
                        context=context,
                        message=f"Duplicate street marker replay on {target_street} with alias-drift OCR variant.",
                    )
                state["_street_marker_conflicts"].append(
                    {
                        "kind": "duplicate_same_street",
                        "event_index": context.get("event_index"),
                        "from_street": current_street,
                        "to_street": target_street,
                        "signature": _marker_signature_from_context(context) or None,
                    }
                )
                continue

            if code == "street_marker_after_hand_close":
                if _should_suppress_after_close_marker_replay_chain(
                    hand=hand,
                    state=state,
                    replay_row=row,
                    close_event_index=close_event_index,
                    close_reason=close_reason,
                    after_close_chain_size=after_close_chain_size,
                ):
                    continue
                self._add_impossible(
                    impossible,
                    code="street_marker_after_hand_close",
                    context=context,
                    message=f"Street marker ({target_street}) detected after hand close marker/result.",
                )
                self._add_forensic_flag(
                    forensic_flags,
                    code="tail_or_replay_marker_after_hand_close",
                    severity="suspicious",
                    context=context,
                    message="Tail/replay street marker detected after hand close.",
                )
                state["_street_marker_conflicts"].append(
                    {
                        "kind": "after_close",
                        "event_index": context.get("event_index"),
                        "from_street": current_street,
                        "to_street": target_street,
                        "signature": _marker_signature_from_context(context) or None,
                    }
                )
                continue

            if code in {"street_turn_before_street_flop", "street_river_before_street_turn", "impossible_street_jump"}:
                self._add_impossible(
                    impossible,
                    code=code,
                    context=context,
                    message=f"Street jump replay from {current_street} to {target_street}.",
                )
                self._add_forensic_flag(
                    forensic_flags,
                    code="unexpected_street_jump",
                    severity="suspicious",
                    context=context,
                    message=f"Unexpected street jump replay from {current_street} to {target_street}.",
                )
                state["_street_marker_conflicts"].append(
                    {
                        "kind": "unexpected_jump",
                        "event_index": context.get("event_index"),
                        "from_street": current_street,
                        "to_street": target_street,
                        "signature": _marker_signature_from_context(context) or None,
                    }
                )
                continue

            if code == "stale_or_replay_street_marker_from_previous_street":
                self._add_forensic_flag(
                    forensic_flags,
                    code="stale_or_replay_street_marker_from_previous_street",
                    severity="suspicious",
                    context=context,
                    message=f"Stale/replay street marker ({target_street}) detected after progression moved on.",
                )
                state["_street_marker_conflicts"].append(
                    {
                        "kind": "stale_or_replay",
                        "event_index": context.get("event_index"),
                        "from_street": current_street,
                        "to_street": target_street,
                        "signature": _marker_signature_from_context(context) or None,
                    }
                )

    def _handle_action_event(
        self,
        *,
        state: Dict[str, Any],
        model_event_type: str,
        actor: Optional[str],
        actor_resolved: bool,
        amount: Optional[int],
        context: Dict[str, Any],
        allowed: List[Dict[str, Any]],
        impossible: List[Dict[str, Any]],
        suspicious: List[Dict[str, Any]],
        forensic_flags: List[Dict[str, Any]],
    ) -> None:
        if state["current_street"] not in BETTING_STREETS:
            self._add_impossible(
                impossible,
                code="impossible_street_jump",
                context=context,
                message="Action occurred outside betting streets.",
            )
            return
        suppress_weak_actor_conflict = _should_suppress_weak_unresolved_actor_conflict(
            state=state,
            actor_resolved=actor_resolved,
        )
        if actor and actor_resolved:
            state["_resolved_actor_action_events"] = int(state.get("_resolved_actor_action_events") or 0) + 1
        elif actor:
            state["_unresolved_actor_action_events"] = int(state.get("_unresolved_actor_action_events") or 0) + 1
        if not actor and not suppress_weak_actor_conflict:
            self._add_forensic_flag(
                forensic_flags,
                code="actor_drift",
                severity="suspicious",
                context=context,
                message="Action has unresolved actor.",
            )
        street_key = str(state.get("current_street") or "")
        if street_key in BETTING_STREETS:
            per_street_actions = dict(state.get("_street_action_events_total_by_street") or {})
            per_street_actions[street_key] = int(per_street_actions.get(street_key, 0) or 0) + 1
            state["_street_action_events_total_by_street"] = per_street_actions

        state["street_closed"] = False
        if actor:
            state["_players_acted_this_street"].add(actor)
            state["players_pending_action"].discard(actor)
            if actor in state["_short_all_in_reopen_blocked"] and model_event_type in {"raises_to", "bets", "all_in"}:
                self._add_forensic_flag(
                    forensic_flags,
                    code="impossible_reopen_after_short_all_in",
                    severity="suspicious",
                    context=context,
                    message="Actor attempted to reopen betting after short all-in block.",
                )
                self._add_suspicious(
                    suspicious,
                    code="impossible_reopen_after_short_all_in",
                    context=context,
                    message="Potential illegal reopen attempt after short all-in.",
                )

        if model_event_type == "folds":
            if actor:
                state["players_folded"].add(actor)
                state["players_in_hand"].discard(actor)
                state["players_pending_action"].discard(actor)
            if state["_unresolved_aggression"] and len(_active_not_all_in(state)) <= 1:
                state["pending_uncalled_return_possible"] = True
                state["uncalled_return_expected_possible"] = True
                state["pending_winner_resolution"] = True
                weak_pending = bool(state.get("_unresolved_aggression_is_weak"))
                state["_pending_uncalled_from_weak_aggression"] = weak_pending
                state["_pending_winner_resolution_is_weak"] = weak_pending
            return

        if model_event_type == "checks":
            bb_option_check = (
                state["current_street"] == "preflop"
                and state["bet_open"]
                and actor is not None
                and actor == state.get("_bb_actor")
                and not state["_preflop_raise_seen"]
            )
            if state["bet_open"] and not bb_option_check:
                self._add_impossible(
                    impossible,
                    code="check_with_open_bet",
                    context=context,
                    message="Check is not valid with open bet.",
                )
                self._add_forensic_flag(
                    forensic_flags,
                    code="check_with_open_bet",
                    severity="impossible",
                    context=context,
                    message="Check observed while bet was open on the same street.",
                )
            if not state["players_pending_action"]:
                state["street_closed"] = True
                self._add_allowed(
                    allowed,
                    code="all_players_checked_or_called_to_next_street",
                    context=context,
                )
            return

        if model_event_type == "calls":
            if not state["bet_open"]:
                self._add_impossible(
                    impossible,
                    code="call_without_open_bet",
                    context=context,
                    message="Call requires open bet.",
                )
                self._add_forensic_flag(
                    forensic_flags,
                    code="call_without_open_bet",
                    severity="impossible",
                    context=context,
                    message="Call observed while no open bet was tracked on this street.",
                )
            _update_commitment(state, actor, amount, "calls")
            if not state["players_pending_action"]:
                state["street_closed"] = True
                state["_unresolved_aggression"] = False
                state["_unresolved_aggression_is_weak"] = False
                state["pending_uncalled_return_possible"] = False
                state["uncalled_return_expected_possible"] = False
                state["_pending_uncalled_from_weak_aggression"] = False
                state["_pending_winner_resolution_is_weak"] = False
                self._add_allowed(
                    allowed,
                    code="all_players_checked_or_called_to_next_street",
                    context=context,
                )
            return

        if model_event_type in {"bets", "raises_to", "all_in"}:
            street = str(state.get("current_street") or "preflop")
            event_index = _safe_int(context.get("event_index"))
            for prev in reversed(list(state.get("_aggression_history") or [])):
                if str(prev.get("street") or "") != street:
                    continue
                if str(prev.get("actor") or "") != str(actor or ""):
                    continue
                if str(prev.get("action") or "") != model_event_type:
                    continue
                if not _amount_is_near_same(amount, _safe_int(prev.get("amount"))):
                    continue
                state["_replay_tail_aggression_candidate"] = {
                    "street": street,
                    "actor": actor,
                    "action": model_event_type,
                    "amount": amount,
                    "event_index": event_index,
                    "matched_event_index": _safe_int(prev.get("event_index")),
                }
                break
            state["_aggression_history"].append(
                {
                    "street": street,
                    "actor": actor,
                    "action": model_event_type,
                    "amount": amount,
                    "event_index": event_index,
                }
            )
            if len(state["_aggression_history"]) > 24:
                state["_aggression_history"] = state["_aggression_history"][-24:]

        if model_event_type == "bets":
            if state["bet_open"]:
                if suppress_weak_actor_conflict:
                    return
                self._add_impossible(
                    impossible,
                    code="bet_after_bet_already_open_on_street",
                    context=context,
                    message="Cannot bet after bet already open on same street.",
                )
                self._add_forensic_flag(
                    forensic_flags,
                    code="bet_after_bet_already_open_on_street",
                    severity="impossible",
                    context=context,
                    message="Bet observed while another open bet was already tracked on this street.",
                )
                return
            state["bet_open"] = True
            if amount is not None:
                state["current_highest_bet"] = int(amount)
                state["last_full_raise_size"] = int(amount)
            state["last_aggressor"] = actor
            state["_unresolved_aggression"] = True
            weak_aggression = bool(suppress_weak_actor_conflict)
            state["_unresolved_aggression_is_weak"] = weak_aggression
            state["pending_uncalled_return_possible"] = True
            state["uncalled_return_expected_possible"] = True
            state["_pending_uncalled_from_weak_aggression"] = weak_aggression
            state["pending_winner_resolution"] = True
            state["_pending_winner_resolution_is_weak"] = weak_aggression
            _update_commitment(state, actor, amount, "bets")
            state["players_pending_action"] = set(_active_not_all_in(state))
            if actor:
                state["players_pending_action"].discard(actor)
            return

        if model_event_type == "raises_to":
            if not state["bet_open"]:
                if suppress_weak_actor_conflict:
                    return
                self._add_impossible(
                    impossible,
                    code="raise_to_without_open_bet",
                    context=context,
                    message="Raise-to requires existing open bet.",
                )
                self._add_forensic_flag(
                    forensic_flags,
                    code="raise_to_without_open_bet",
                    severity="impossible",
                    context=context,
                    message="Raise-to observed while no open bet was tracked on this street.",
                )
                return
            if amount is None:
                self._add_suspicious(
                    suspicious,
                    code="raise_to_without_amount_detail",
                    context=context,
                    message="Raise without amount cannot be fully validated.",
                )
            else:
                if int(amount) <= int(state["current_highest_bet"]):
                    self._add_suspicious(
                        suspicious,
                        code="raise_to_not_increasing_highest_bet",
                        context=context,
                        message="Raise-to did not increase current highest bet.",
                    )
                raise_size = int(amount) - int(state["current_highest_bet"])
                min_full_raise = int(state["last_full_raise_size"] or state["current_highest_bet"] or 0)
                if raise_size > 0 and raise_size >= min_full_raise:
                    state["last_full_raise_size"] = int(raise_size)
                elif raise_size > 0:
                    state["_short_all_in_reopen_blocked"] = set(state["_players_acted_this_street"])
                    state["_short_all_in_reopen_blocked"].discard(actor or "")
            state["bet_open"] = True
            if amount is not None and int(amount) > int(state["current_highest_bet"]):
                state["current_highest_bet"] = int(amount)
            state["last_aggressor"] = actor
            state["_unresolved_aggression"] = True
            weak_aggression = bool(suppress_weak_actor_conflict)
            state["_unresolved_aggression_is_weak"] = weak_aggression
            state["pending_uncalled_return_possible"] = True
            state["uncalled_return_expected_possible"] = True
            state["_pending_uncalled_from_weak_aggression"] = weak_aggression
            state["pending_winner_resolution"] = True
            state["_pending_winner_resolution_is_weak"] = weak_aggression
            _update_commitment(state, actor, amount, "raises_to")
            state["players_pending_action"] = set(_active_not_all_in(state))
            if actor:
                state["players_pending_action"].discard(actor)
            if state["current_street"] == "preflop":
                state["_preflop_raise_seen"] = True
            return

        if model_event_type == "all_in":
            self._handle_all_in_event(
                state=state,
                actor=actor,
                actor_resolved=actor_resolved,
                amount=amount,
                context=context,
                allowed=allowed,
                impossible=impossible,
                suspicious=suspicious,
                forensic_flags=forensic_flags,
            )

    def _handle_all_in_event(
        self,
        *,
        state: Dict[str, Any],
        actor: Optional[str],
        actor_resolved: bool,
        amount: Optional[int],
        context: Dict[str, Any],
        allowed: List[Dict[str, Any]],
        impossible: List[Dict[str, Any]],
        suspicious: List[Dict[str, Any]],
        forensic_flags: List[Dict[str, Any]],
    ) -> None:
        if state["current_street"] in {"flop", "turn", "river"} and amount is None:
            self._add_impossible(
                impossible,
                code="all_in_without_amount_on_postflop",
                context=context,
                message="Postflop all-in requires amount for safe state transition.",
            )
            self._add_forensic_flag(
                forensic_flags,
                code="all_in_without_amount_on_postflop",
                severity="impossible",
                context=context,
                message="Postflop all-in without amount was rejected by safe rules layer.",
            )
            return

        if actor:
            state["players_all_in"].add(actor)
            state["players_pending_action"].discard(actor)
        state["all_in_seen_on_street"] = True
        state["pending_all_in_resolution"] = True
        state["pending_winner_resolution"] = True
        actor_commitment = int(state["_street_commitments"].get(actor, 0) or 0) if actor else 0
        resulting_commitment = actor_commitment
        if amount is not None:
            if int(amount) > actor_commitment:
                resulting_commitment = int(amount)
            else:
                resulting_commitment = int(actor_commitment + max(0, int(amount)))

        if not state["bet_open"]:
            weak_aggression = _should_suppress_weak_unresolved_actor_conflict(
                state=state,
                actor_resolved=actor_resolved,
            )
            state["bet_open"] = True
            state["current_highest_bet"] = max(int(state["current_highest_bet"]), int(resulting_commitment))
            if amount is not None:
                state["last_full_raise_size"] = int(amount)
            state["last_aggressor"] = actor
            state["_unresolved_aggression"] = True
            state["_unresolved_aggression_is_weak"] = bool(weak_aggression)
            state["pending_uncalled_return_possible"] = True
            state["uncalled_return_expected_possible"] = True
            state["_pending_uncalled_from_weak_aggression"] = bool(weak_aggression)
            state["_pending_winner_resolution_is_weak"] = bool(weak_aggression)
            _update_commitment(state, actor, amount, "all_in")
            state["players_pending_action"] = set(_active_not_all_in(state))
            if actor:
                state["players_pending_action"].discard(actor)
            return

        if resulting_commitment <= int(state["current_highest_bet"]):
            _update_commitment(state, actor, amount, "all_in")
            if not state["players_pending_action"]:
                state["_unresolved_aggression"] = False
                state["_unresolved_aggression_is_weak"] = False
                state["pending_all_in_resolution"] = False
                state["pending_uncalled_return_possible"] = False
                state["uncalled_return_expected_possible"] = False
                state["_pending_uncalled_from_weak_aggression"] = False
                state["_pending_winner_resolution_is_weak"] = False
                self._add_allowed(
                    allowed,
                    code="all_players_checked_or_called_to_next_street",
                    context=context,
                )
        else:
            raise_size = int(resulting_commitment) - int(state["current_highest_bet"])
            min_full_raise = int(state["last_full_raise_size"] or state["current_highest_bet"] or 0)
            if raise_size < min_full_raise:
                state["_short_all_in_reopen_blocked"] = set(state["_players_acted_this_street"])
                state["_short_all_in_reopen_blocked"].discard(actor or "")
            else:
                state["last_full_raise_size"] = int(raise_size)
            state["current_highest_bet"] = int(resulting_commitment)
            state["last_aggressor"] = actor
            state["_unresolved_aggression"] = True
            weak_aggression = _should_suppress_weak_unresolved_actor_conflict(
                state=state,
                actor_resolved=actor_resolved,
            )
            state["_unresolved_aggression_is_weak"] = bool(weak_aggression)
            state["pending_uncalled_return_possible"] = True
            state["uncalled_return_expected_possible"] = True
            state["_pending_uncalled_from_weak_aggression"] = bool(weak_aggression)
            state["_pending_winner_resolution_is_weak"] = bool(weak_aggression)
            _update_commitment(state, actor, amount, "all_in")
            state["players_pending_action"] = set(_active_not_all_in(state))
            if actor:
                state["players_pending_action"].discard(actor)

        if len(state["players_all_in"]) >= 1 and len(_active_not_all_in(state)) >= 1:
            state["side_pot_possible"] = True
            state["_lifecycle_markers"]["side_pot_possible"] = True

    def _handle_win_event(
        self,
        *,
        state: Dict[str, Any],
        model_event_type: str,
        actor: Optional[str],
        amount: Optional[int],
        context: Dict[str, Any],
        allowed: List[Dict[str, Any]],
        impossible: List[Dict[str, Any]],
        suspicious: List[Dict[str, Any]],
        forensic_flags: List[Dict[str, Any]],
    ) -> None:
        signature = _pot_resolution_signature(
            model_event_type=model_event_type,
            actor=actor,
            amount=amount,
            context=context,
        )
        if signature and signature in state["_winner_event_signatures"]:
            self._add_forensic_flag(
                forensic_flags,
                code="duplicate_winner_event_snapshot",
                severity="suspicious",
                context=context,
                message="Duplicate winner snapshot ignored (no extra state shift).",
            )
            return
        if signature:
            state["_winner_event_signatures"].add(signature)
            state["_winner_event_contexts"].append(
                {
                    "event_index": context.get("event_index"),
                    "event_type": context.get("event_type"),
                    "actor": actor,
                    "amount": amount,
                    "line_hash": context.get("line_hash"),
                }
            )

        if state["hand_is_closed"] and model_event_type == "wins_main_pot":
            self._add_impossible(
                impossible,
                code="wins_main_pot_after_hand_closed",
                context=context,
                message="Main-pot winner cannot be emitted after hand close.",
            )
            self._add_forensic_flag(
                forensic_flags,
                code="winner_after_hand_close",
                severity="impossible",
                context=context,
                message="Winner event appeared after hand lifecycle was already closed.",
            )
            return

        active_now = _active_not_all_in(state)
        if len(active_now) > 1 and state["current_street"] in BETTING_STREETS and state["_unresolved_aggression"]:
            self._add_impossible(
                impossible,
                code="wins_main_pot_before_reasonable_betting_conflict_resolution",
                context=context,
                message="Winner emitted while betting conflict may still be unresolved.",
            )
        elif model_event_type == "wins_main_pot" and state["current_street"] in BETTING_STREETS:
            if len(active_now) > 1 and state["pending_winner_resolution"] and not state["showdown_reached"]:
                self._add_suspicious(
                    suspicious,
                    code="wins_main_pot_before_reasonable_betting_conflict_resolution",
                    context=context,
                    message="Winner resolved before clear showdown-like or fold-complete finish.",
                )

        if model_event_type == "wins_side_pot":
            state["side_pot_possible"] = True
            state["_side_winner_seen"] = True
            state["_lifecycle_markers"]["side_pot_possible"] = True
            state["_last_strong_anchor_event_index"] = context.get("event_index")
        if model_event_type == "wins_main_pot":
            state["_winner_seen"] = True
            state["main_pot_awarded"] = True
            state["_last_strong_anchor_event_index"] = context.get("event_index")

        weak_pending_uncalled = bool(
            state.get("_pending_uncalled_from_weak_aggression")
            and not _has_reliable_actor_context(state)
        )
        if state["pending_uncalled_return_possible"] and model_event_type == "wins_main_pot" and not weak_pending_uncalled:
            self._add_suspicious(
                suspicious,
                code="winner_without_explicit_uncalled_resolution",
                context=context,
                message="Main winner seen while uncalled return may still be expected.",
            )
            self._add_forensic_flag(
                forensic_flags,
                code="pot_resolution_inconsistency",
                severity="suspicious",
                context=context,
                message="Potential inconsistency between aggression tail and pot resolution.",
            )
            if state["uncalled_return_expected_possible"]:
                self._add_forensic_flag(
                    forensic_flags,
                    code="pot_resolution_inconsistency",
                    severity="suspicious",
                    context=context,
                    message="Uncalled return was expected but winner appeared first.",
                )

        if state["current_street"] == "river" and len(state["players_in_hand"]) >= 2:
            state["showdown_reached"] = True
            state["_lifecycle_markers"]["showdown_reached"] = True

        state["hand_is_closed"] = True
        state["winner_resolution_seen"] = True
        state["pending_winner_resolution"] = False
        state["_lifecycle_markers"]["hand_closed"] = True
        state["_lifecycle_markers"]["winner_resolution_seen"] = True
        state["_lifecycle_markers"]["main_pot_only"] = bool(
            state["_winner_seen"] and not state["_side_winner_seen"] and not state["side_pot_possible"]
        )
        state["hand_is_open"] = False
        state["current_street"] = "hand_end"
        state["street_closed"] = True
        state["players_pending_action"] = set()
        state["_unresolved_aggression"] = False
        state["pending_uncalled_return_possible"] = False
        state["uncalled_return_expected_possible"] = False
        state["pending_all_in_resolution"] = False
        state["_pending_uncalled_from_weak_aggression"] = False
        state["_pending_winner_resolution_is_weak"] = False
        state["_unresolved_aggression_is_weak"] = False

        self._add_allowed(
            allowed,
            code="aggression_to_folds_to_uncalled_bet_returned_to_wins_main_pot_to_hand_end",
            context=context,
        )
        if state["showdown_reached"] or model_event_type == "wins_side_pot":
            self._add_allowed(
                allowed,
                code="all_in_branch_to_reduced_or_no_action_to_runout_to_showdown_or_hand_end",
                context=context,
            )

    def _finalize_state_checks(
        self,
        *,
        state: Dict[str, Any],
        suspicious: List[Dict[str, Any]],
        forensic_flags: List[Dict[str, Any]],
        allowed: List[Dict[str, Any]],
        seen_model_events: Set[str],
        close_event_index: Optional[int],
        close_reason: str,
        impossible: List[Dict[str, Any]],
    ) -> None:
        suppress_replay_tail = _is_replay_tail_aggression_noise(
            state=state,
            close_event_index=close_event_index,
            close_reason=close_reason,
        )

        if state["_unresolved_aggression"] and not state["hand_is_closed"] and not suppress_replay_tail:
            self._add_forensic_flag(
                forensic_flags,
                code="orphan_aggression_without_matching_resolution",
                severity="suspicious",
                context={"event_index": None, "event_type": "end_of_hand", "model_event_type": "end_of_hand"},
                message="Aggression remained unresolved at hand end.",
            )
            self._add_suspicious(
                suspicious,
                code="orphan_aggression_without_matching_resolution",
                context={"event_index": None, "event_type": "end_of_hand", "model_event_type": "end_of_hand"},
                message="Missing conflict resolution for final aggression.",
            )

        if state["players_pending_action"] and not state["hand_is_closed"]:
            self._add_forensic_flag(
                forensic_flags,
                code="unresolved_pending_action_order",
                severity="suspicious",
                context={"event_index": None, "event_type": "end_of_hand", "model_event_type": "end_of_hand"},
                message="Pending action order unresolved at hand end.",
            )

        if state["pending_winner_resolution"] and not state["winner_resolution_seen"]:
            suppress_weak_pending_winner = bool(
                state.get("_pending_winner_resolution_is_weak")
                and not _has_reliable_actor_context(state)
            )
            if not suppress_replay_tail and not suppress_weak_pending_winner:
                self._add_suspicious(
                    suspicious,
                    code="wins_main_pot_before_reasonable_betting_conflict_resolution",
                    context={"event_index": None, "event_type": "end_of_hand", "model_event_type": "end_of_hand"},
                    message="Winner resolution was expected but not observed by hand close.",
                )
                self._add_forensic_flag(
                    forensic_flags,
                    code="pot_resolution_inconsistency",
                    severity="suspicious",
                    context={"event_index": None, "event_type": "end_of_hand", "model_event_type": "end_of_hand"},
                    message="Pending winner resolution remained open at hand end.",
                )

        if (
            state["side_pot_possible"]
            and "wins_side_pot" not in seen_model_events
            and "all_in" in seen_model_events
            and "wins_main_pot" in seen_model_events
        ):
            self._add_forensic_flag(
                forensic_flags,
                code="pot_resolution_inconsistency",
                severity="suspicious",
                context={"event_index": None, "event_type": "end_of_hand", "model_event_type": "end_of_hand"},
                message="Side pot possible but side-pot resolution not observed.",
            )

        if not state["side_pot_possible"] and state["_winner_seen"] and not state["_side_winner_seen"]:
            self._add_allowed(
                allowed,
                code="all_players_checked_or_called_to_next_street",
                context={"event_index": None, "event_type": "end_of_hand", "model_event_type": "end_of_hand"},
            )

        conflicts = list(state.get("_street_marker_conflicts") or [])
        suppress_event_indices = _suppressible_duplicate_marker_conflict_event_indices(state)
        if suppress_event_indices:
            suspicious[:] = [
                row
                for row in suspicious
                if not (
                    str(row.get("code") or "") == "duplicate_street_marker_on_current_street"
                    and (_safe_int(row.get("event_index")) in suppress_event_indices)
                )
            ]
            forensic_flags[:] = [
                row
                for row in forensic_flags
                if not (
                    str(row.get("code") or "") in {"duplicate_street_marker_on_same_street", "duplicate_street_marker_alias_drift_same_street"}
                    and (_safe_int(row.get("event_index")) in suppress_event_indices)
                )
            ]
            filtered_conflicts: List[Dict[str, Any]] = []
            for row in conflicts:
                row_idx = _safe_int(row.get("event_index"))
                if str(row.get("kind") or "") == "duplicate_same_street" and row_idx in suppress_event_indices:
                    continue
                filtered_conflicts.append(row)
            conflicts = filtered_conflicts
            state["_street_marker_conflicts"] = list(filtered_conflicts)

        if len(conflicts) >= 2:
            self._add_impossible(
                impossible,
                code="multiple_conflicting_street_transitions_in_one_hand",
                context={"event_index": None, "event_type": "end_of_hand", "model_event_type": "end_of_hand"},
                message="Multiple conflicting street-marker transitions detected within one hand.",
            )
            self._add_forensic_flag(
                forensic_flags,
                code="multiple_conflicting_street_transitions_in_one_hand",
                severity="suspicious",
                context={"event_index": None, "event_type": "end_of_hand", "model_event_type": "end_of_hand"},
                message="Multiple conflicting street-marker transitions observed in one hand.",
            )

        if close_event_index is not None and close_reason in {"next_hand_start", "closed_by_next_ante_cycle"}:
            for row in conflicts:
                event_index = _safe_int(row.get("event_index"))
                if event_index is None:
                    continue
                if event_index > int(close_event_index):
                    continue
                if int(close_event_index) - int(event_index) <= 2:
                    self._add_forensic_flag(
                        forensic_flags,
                        code="tail_or_replay_street_marker_near_next_hand_boundary",
                        severity="suspicious",
                        context={
                            "event_index": event_index,
                            "event_type": "street_marker_replay",
                            "model_event_type": "street_marker_replay",
                            "street": str(row.get("to_street") or ""),
                        },
                        message="Tail/replay street marker detected close to next-hand boundary.",
                    )
                    break

    def _build_confidence(self, *, penalties: List[Dict[str, Any]]) -> Dict[str, Any]:
        score = 1.0
        for row in penalties:
            score -= float(row.get("weight") or 0.0)
        score = max(0.0, round(score, 3))
        if score >= 0.85:
            tier = "high"
        elif score >= 0.65:
            tier = "medium"
        else:
            tier = "low"
        return {
            "score": float(score),
            "tier": tier,
            "scoring_policy": "1.0 - impossible*0.18 - suspicious*0.06 - forensic_soft*0.04",
            "penalties": penalties,
        }

    def _build_event_mapping(self) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        seen: Set[str] = set()
        for source_event, model_event in MODEL_EVENT_ALIASES.items():
            key = f"{source_event}->{model_event}"
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "canonical_event_type": source_event,
                    "rules_event_type": model_event,
                    "state_effect": EVENT_MAPPING_DESCRIPTION.get(model_event, "state_effect_not_documented"),
                }
            )
        out.sort(key=lambda row: (row["rules_event_type"], row["canonical_event_type"]))
        return out

    def _build_gap_analysis(self, *, seen_model_events: Set[str]) -> Dict[str, Any]:
        supported_well = [
            "posts_ante",
            "posts_small_blind",
            "posts_big_blind",
            "folds",
            "raises_to",
            "bets",
            "street_flop",
            "street_turn",
            "street_river",
            "uncalled_bet_returned",
            "wins_main_pot",
            "hand_opened",
            "hand_closed",
        ]
        supported_partial = [
            "calls",
            "checks",
            "all_in",
            "wins_side_pot",
            "showdown_marker",
            "side_pot_possible",
            "showdown_reached",
            "main_pot_only",
        ]
        missing = sorted(set(FULL_POKER_MODEL_EVENT_TYPES) - set(supported_well) - set(supported_partial))
        transitions_now = [
            "street_progression_order",
            "check_call_bet_raise_gate_validation_when_events_present",
            "action_after_hand_closed",
            "duplicate_street_marker_and_street_jump_detection",
            "uncalled_return_requires_uncovered_aggression",
            "action_from_folded_or_all_in_actor_rejection",
        ]
        transitions_blocked = [
            "strict_pending_action_order_resolution_for_every_spot",
            "deterministic_all_in_reopen_math_for_short_raise_branches",
            "full_side_pot_resolution_validation_chain",
            "strict_showdown_requirement_validation_for_multiway_runouts",
        ]
        next_minimal_step = [
            "stabilize calls/checks actor+amount extraction on postflop chat lines",
            "promote is_all_in to canonical all_in with subtype(open/call/raise) metadata",
            "emit explicit pot-resolution linkage between uncalled_bet_returned and winner events",
            "add deterministic per-street seat-order helper for pending action closure checks",
        ]
        return {
            "full_model_event_types": list(FULL_POKER_MODEL_EVENT_TYPES),
            "supported_well": [ev for ev in supported_well if ev in seen_model_events or ev in {"hand_opened", "hand_closed"}],
            "supported_partial": [ev for ev in supported_partial if ev in seen_model_events or ev in {"side_pot_possible", "showdown_reached", "main_pot_only"}],
            "missing": missing,
            "transitions_validated_now": transitions_now,
            "transitions_not_reliably_validated_yet": transitions_blocked,
            "minimal_next_step_for_postflop": next_minimal_step,
        }

    def _public_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "current_street": state["current_street"],
            "hand_is_open": bool(state["hand_is_open"]),
            "hand_is_closed": bool(state["hand_is_closed"]),
            "showdown_reached": bool(state["showdown_reached"]),
            "bet_open": bool(state["bet_open"]),
            "current_highest_bet": int(state["current_highest_bet"]),
            "last_full_raise_size": _safe_int(state["last_full_raise_size"]),
            "last_aggressor": state["last_aggressor"],
            "players_in_hand": sorted(set(state["players_in_hand"])),
            "players_folded": sorted(set(state["players_folded"])),
            "players_all_in": sorted(set(state["players_all_in"])),
            "all_in_seen_on_street": bool(state["all_in_seen_on_street"]),
            "pending_all_in_resolution": bool(state["pending_all_in_resolution"]),
            "pending_winner_resolution": bool(state["pending_winner_resolution"]),
            "winner_resolution_seen": bool(state["winner_resolution_seen"]),
            "players_pending_action": sorted(set(state["players_pending_action"])),
            "street_closed": bool(state["street_closed"]),
            "side_pot_possible": bool(state["side_pot_possible"]),
            "pending_uncalled_return_possible": bool(state["pending_uncalled_return_possible"]),
            "uncalled_return_expected_possible": bool(state["uncalled_return_expected_possible"]),
            "main_pot_awarded": bool(state["main_pot_awarded"]),
            "lifecycle_markers": dict(state["_lifecycle_markers"]),
            "street_marker_transition_history_count": int(len(state.get("_street_marker_transition_history") or [])),
            "street_marker_conflicts_count": int(len(state.get("_street_marker_conflicts") or [])),
        }

    def _add_allowed(self, bucket: List[Dict[str, Any]], code: str, *, context: Dict[str, Any]) -> None:
        bucket.append(
            {
                "type": "allowed",
                "code": str(code),
                "event_index": context.get("event_index"),
                "event_type": context.get("event_type"),
                "model_event_type": context.get("model_event_type"),
                "street": context.get("street"),
            }
        )

    def _add_impossible(
        self,
        bucket: List[Dict[str, Any]],
        *,
        code: str,
        context: Dict[str, Any],
        message: str,
    ) -> None:
        bucket.append(
            {
                "type": "impossible",
                "code": str(code),
                "message": str(message),
                "event_index": context.get("event_index"),
                "event_type": context.get("event_type"),
                "model_event_type": context.get("model_event_type"),
                "actor": context.get("actor"),
                "street": context.get("street"),
            }
        )

    def _add_suspicious(
        self,
        bucket: List[Dict[str, Any]],
        *,
        code: str,
        context: Dict[str, Any],
        message: str,
    ) -> None:
        bucket.append(
            {
                "type": "suspicious",
                "code": str(code),
                "message": str(message),
                "event_index": context.get("event_index"),
                "event_type": context.get("event_type"),
                "model_event_type": context.get("model_event_type"),
                "actor": context.get("actor"),
                "street": context.get("street"),
            }
        )

    def _add_forensic_flag(
        self,
        bucket: List[Dict[str, Any]],
        *,
        code: str,
        severity: str,
        context: Dict[str, Any],
        message: str,
    ) -> None:
        bucket.append(
            {
                "code": str(code),
                "severity": str(severity),
                "message": str(message),
                "event_index": context.get("event_index"),
                "event_type": context.get("event_type"),
                "model_event_type": context.get("model_event_type"),
                "actor": context.get("actor"),
                "street": context.get("street"),
            }
        )

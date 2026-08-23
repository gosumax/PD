"""Enrich assembled betting hands with authoritative visual card evidence.

This module is deliberately downstream of action reconstruction.  It never
creates betting events and never feeds card identities back into Rules.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from difflib import SequenceMatcher
import hashlib
from itertools import combinations
import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from app.models.frame_record import FrameResult
from app.poker.primary_ledger_projection import project_primary_ledger_events
from app.poker.canonical_hand_start import publish_canonical_hand_start_state
from app.poker.authoritative_hand_events import (
    attach_authoritative_hand_events_shadow,
)
from app.vision.cards import BOARD_SLOT_NAMES, UNKNOWN_CARD


_RANK_VALUE = {rank: index for index, rank in enumerate("23456789TJQKA", start=2)}
_HAND_RANK_NAMES = {
    8: "straight_flush",
    7: "four_of_a_kind",
    6: "full_house",
    5: "flush",
    4: "straight",
    3: "three_of_a_kind",
    2: "two_pair",
    1: "one_pair",
    0: "high_card",
}


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _actor(event: Mapping[str, Any]) -> str:
    return str(
        event.get("actor")
        or event.get("nick_resolved")
        or event.get("nick_raw")
        or ""
    ).strip()


def _identity_token(value: Any) -> str:
    return "".join(char for char in str(value or "").casefold() if char.isalnum())


def _identity_quality(value: Any) -> bool:
    token = _identity_token(value)
    return len(token) >= 4 and sum(char.isalpha() for char in token) >= 3


def _identity_similarity(left: Any, right: Any) -> float:
    a = _identity_token(left)
    b = _identity_token(right)
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


_RAW_IDENTITY_EVIDENCE_KEYS = {
    "source", "raw_evidence", "raw_frozen_identity",
    "identity_raw_before_cross_hand_consensus", "actor_raw", "nick_raw",
    "raw_player_evidence", "raw_variants", "raw_line", "normalized_line",
}


def _rewrite_actor_fields(value: Any, aliases: Mapping[str, str]) -> None:
    if isinstance(value, list):
        for index, row in enumerate(value):
            if isinstance(row, str) and row in aliases:
                value[index] = aliases[row]
            else:
                _rewrite_actor_fields(row, aliases)
        return
    if not isinstance(value, dict):
        return
    if bool(value.get("locked")) and value.get("fingerprint") and (
        value.get("version") == "canonical_hand_start.v1"
    ):
        return
    for raw_key in list(value):
        if raw_key in _RAW_IDENTITY_EVIDENCE_KEYS:
            continue
        nested = value[raw_key]
        if (
            raw_key == "canonical_hand_start_state"
            and isinstance(nested, Mapping)
            and bool(nested.get("locked"))
            and nested.get("fingerprint")
        ):
            continue
        canonical_key = aliases.get(str(raw_key), raw_key)
        if isinstance(nested, str) and nested in aliases:
            if raw_key in {
                "actor", "nick_resolved", "player_name", "expected_actor", "player"
            }:
                value.setdefault("identity_raw_before_cross_hand_consensus", nested)
            nested = aliases[nested]
        if canonical_key != raw_key:
            value.pop(raw_key)
            if canonical_key not in value or value[canonical_key] is None:
                value[canonical_key] = nested
            nested = value[canonical_key]
        else:
            value[raw_key] = nested
        _rewrite_actor_fields(nested, aliases)


def canonicalize_cross_hand_identities(
    hands: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Resolve repeated same-seat OCR variants without joining real occupants."""
    strict_occupant_contract = any(
        hand.get("occupant_continuity_contract") or hand.get("occupant_by_seat")
        for hand in hands
    )

    def scope_for(hand: Mapping[str, Any], seat: int) -> tuple[str, str, int] | None:
        if not strict_occupant_contract:
            return ("LEGACY_DIAGNOSTIC", "legacy-sequence", int(seat))
        raw = dict(hand.get("occupant_by_seat") or {})
        occupant = dict(raw.get(int(seat)) or raw.get(str(int(seat))) or {})
        source_identity = str(
            occupant.get("source_identity")
            or hand.get("source_identity")
            or ""
        ).strip()
        interval_id = str(occupant.get("interval_id") or "").strip()
        if (
            str(occupant.get("status") or "").upper() != "PROVEN"
            or not source_identity
            or not interval_id
        ):
            return None
        return (source_identity, interval_id, int(seat))

    variants: Dict[tuple[str, str, int], Counter[str]] = defaultdict(Counter)
    blocked_no_authority = 0
    for hand in hands:
        for seat, player in dict(hand.get("seat_map") or {}).items():
            name = str(player or "").strip()
            scope = scope_for(hand, int(seat))
            if name and scope is not None:
                variants[scope][name] += 1
            elif name:
                blocked_no_authority += 1

    canonical_by_scope: Dict[tuple[str, str, int], Dict[str, str]] = {}
    for scope, counts in variants.items():
        high = [name for name in counts if _identity_quality(name)]
        aliases: Dict[str, str] = {}
        for name in counts:
            similar = [
                candidate
                for candidate in high
                if _identity_similarity(name, candidate) >= 0.78
            ]
            if similar:
                aliases[name] = max(
                    similar,
                    key=lambda candidate: (counts[candidate], len(_identity_token(candidate)), candidate),
                )
            elif not _identity_quality(name) and high:
                ordered = sorted(
                    high,
                    key=lambda candidate: (counts[candidate], len(_identity_token(candidate)), candidate),
                    reverse=True,
                )
                dominant = ordered[0]
                runner_up = counts[ordered[1]] if len(ordered) > 1 else 0
                if counts[dominant] >= 2 and counts[dominant] > runner_up:
                    aliases[name] = dominant
            else:
                aliases[name] = name
        canonical_by_scope[scope] = aliases

    blocked_by_occupant_change = 0
    blocked_by_source_change = 0
    scopes_by_seat: Dict[int, List[tuple[str, str, int]]] = defaultdict(list)
    for scope in variants:
        scopes_by_seat[int(scope[2])].append(scope)
    for seat_scopes in scopes_by_seat.values():
        for left_index, left_scope in enumerate(seat_scopes):
            for right_scope in seat_scopes[left_index + 1 :]:
                similar_cross_scope = any(
                    _identity_similarity(left, right) >= 0.78
                    for left in variants[left_scope]
                    for right in variants[right_scope]
                )
                if not similar_cross_scope:
                    continue
                if left_scope[0] != right_scope[0]:
                    blocked_by_source_change += 1
                else:
                    blocked_by_occupant_change += 1

    report_rows: List[Dict[str, Any]] = []
    locked_rebuilds = 0
    for hand in hands:
        old_map = {int(seat): str(player) for seat, player in dict(hand.get("seat_map") or {}).items()}
        new_map = {
            seat: canonical_by_scope.get(scope_for(hand, seat), {}).get(player, player)
            for seat, player in old_map.items()
        }
        alias_targets: Dict[str, set[str]] = defaultdict(set)
        old_name_counts = Counter(old_map.values())
        for seat in old_map:
            if old_map[seat] != new_map[seat]:
                alias_targets[old_map[seat]].add(new_map[seat])
        aliases = {
            old: next(iter(targets))
            for old, targets in alias_targets.items()
            if len(targets) == 1 and old_name_counts[old] == 1
        }
        if not aliases:
            continue
        locked_start_before_alias = bool(
            isinstance(hand.get("canonical_hand_start_state"), Mapping)
            and hand.get("canonical_hand_start_state", {}).get("locked")
            and hand.get("canonical_hand_start_state", {}).get("fingerprint")
        )
        hand["seat_map"] = new_map
        hand["identity_aliases"] = [
            {
                "seat_no": seat,
                "raw_frozen_identity": old_map[seat],
                "canonical_identity": new_map[seat],
                "source": "cross_hand_same_seat_repeated_identity_consensus",
                "occupant_interval_id": (
                    scope_for(hand, seat)[1] if scope_for(hand, seat) else None
                ),
            }
            for seat in sorted(old_map)
            if old_map[seat] != new_map[seat]
        ]
        hand["active_players_at_hand_start"] = [
            aliases.get(str(player), str(player))
            for player in list(hand.get("active_players_at_hand_start") or [])
        ]
        starting = dict(hand.get("starting_stacks") or {})
        hand["starting_stacks"] = {
            aliases.get(str(player), str(player)): value
            for player, value in starting.items()
        }
        table = hand.get("table")
        if isinstance(table, dict):
            table["seat_map"] = deepcopy(new_map)
        for stack in list(hand.get("stack_records") or []):
            if isinstance(stack, dict):
                stack["player"] = aliases.get(str(stack.get("player")), stack.get("player"))
        _rewrite_actor_fields(hand, aliases)
        if locked_start_before_alias:
            publish_canonical_hand_start_state(hand)
            locked_rebuilds += 1
        report_rows.extend(hand["identity_aliases"])
    return {
        "status": "CANONICALIZED" if report_rows else "NO_ALIASES",
        "aliases": report_rows,
        "locked_start_rebuild_required": int(locked_rebuilds),
        "locked_start_state_rewritten": False,
        "blocked_by_occupant_change": int(blocked_by_occupant_change),
        "blocked_by_source_change": int(blocked_by_source_change),
        "blocked_no_occupant_authority": int(blocked_no_authority),
        "unsafe_cross_interval_attempts_rejected": int(
            blocked_by_occupant_change + blocked_by_source_change
        ),
        "policy": (
            "same_source_same_seat_same_proven_occupant_interval_consensus_only"
            if strict_occupant_contract
            else "legacy_diagnostic_same_seat_consensus"
        ),
    }


def _epoch_ranges(
    authoritative_epochs: Optional[Iterable[Mapping[str, Any]]],
) -> Dict[str, Tuple[int, Optional[int]]]:
    out: Dict[str, Tuple[int, Optional[int]]] = {}
    for epoch in list(authoritative_epochs or []):
        epoch_id = str(epoch.get("epoch_id") or "").strip()
        start = _safe_int(dict(epoch.get("start_boundary") or {}).get("absolute_frame_index"))
        end = _safe_int(dict(epoch.get("end_boundary") or {}).get("absolute_frame_index"))
        if epoch_id and start is not None:
            out[epoch_id] = (start, end)
    return out


def _frames_for_hand(
    hand: Mapping[str, Any],
    frame_results: Sequence[FrameResult],
    ranges: Mapping[str, Tuple[int, Optional[int]]],
    *,
    only_hand: bool,
) -> List[FrameResult]:
    epoch_id = str(hand.get("authoritative_epoch_id") or "").strip()
    start = _safe_int(hand.get("authoritative_epoch_start_frame"))
    end = _safe_int(hand.get("authoritative_epoch_end_frame"))
    if epoch_id in ranges:
        start, end = ranges[epoch_id]
    if start is not None:
        selected = [
            frame
            for frame in frame_results
            if int(frame.parser_meta.frame_index) >= start
            # A closed epoch's end boundary is the final observation assigned
            # to that hand (often the only sampled showdown/result frame).
            # The following epoch starts on a later absolute frame.
            and (end is None or int(frame.parser_meta.frame_index) <= end)
        ]
        # Hand-number boundaries are deliberately backdated to the first
        # changed ROI frame.  The OCR consensus that confirms that boundary
        # arrives one or more sampled frames later.  Until that decision frame
        # the FrameParser's monotonic visual-card state still belongs to the
        # previous hand, so those rows must never be attached to the new hand.
        # Keep the decision frame itself: FrameParser resets visual card state
        # before observing its board ROI.
        decision_frames = [
            int(frame.parser_meta.frame_index)
            for frame in selected
            if bool(frame.table_context.hand_number_boundary_emitted)
            and _safe_int(frame.table_context.hand_number_boundary_frame_index) == start
        ]
        if decision_frames:
            decision_frame = min(decision_frames)
            selected = [
                frame
                for frame in selected
                if int(frame.parser_meta.frame_index) >= decision_frame
            ]
        return selected
    if only_hand:
        return list(frame_results)
    return []


def _room_hand_number(frames: Sequence[FrameResult]) -> Dict[str, Any]:
    observations = [
        (int(frame.parser_meta.frame_index), str(frame.table_context.hand_number))
        for frame in frames
        if str(frame.table_context.hand_number or "").strip()
    ]
    counts = Counter(value for _frame, value in observations)
    ordered = counts.most_common()
    if not ordered:
        return {
            "value": None,
            "status": "UNKNOWN",
            "confidence": 0.0,
            "source_frames": [],
            "candidates": {},
        }
    best, support = ordered[0]
    runner_up = ordered[1][1] if len(ordered) > 1 else 0
    authoritative = bool(support >= 2 and support > runner_up)
    return {
        "value": best if authoritative else None,
        "recognized_candidate": best,
        "status": "AUTHORITATIVE" if authoritative else "UNRESOLVED",
        "confidence": round(support / max(1, len(observations)), 4),
        "source_frames": [frame for frame, value in observations if value == best],
        "candidates": dict(sorted(counts.items())),
        "source": "global.hand_number_roi",
    }


def _best_slot_record(
    frames: Sequence[FrameResult], slot_name: str
) -> Dict[str, Any]:
    rows: List[Tuple[int, Dict[str, Any]]] = []
    present = False
    for frame in frames:
        row = dict((frame.table_context.board_slots or {}).get(slot_name) or {})
        if not row:
            continue
        present = present or str(row.get("presence_state") or "") == "PRESENT"
        rows.append((int(frame.parser_meta.frame_index), row))
    if not rows:
        return {
            "slot": slot_name,
            "presence_state": "ABSENT",
            "card": UNKNOWN_CARD,
            "recognized_candidate": None,
            "authoritative": False,
            "status": "ABSENT",
            "confidence": 0.0,
            "second_best_margin": 0.0,
            "temporal_support": 0,
            "source_frames": [],
            "recognition_method": None,
            "source": "visual_card_asset_match",
        }
    authoritative_cards = {
        str(row.get("card"))
        for _frame, row in rows
        if row.get("authoritative") and str(row.get("card") or "") != UNKNOWN_CARD
    }
    candidates = Counter(
        str(row.get("recognized_candidate"))
        for _frame, row in rows
        if str(row.get("recognized_candidate") or "").strip()
    )
    best = max(
        rows,
        key=lambda item: (
            int(item[1].get("temporal_support") or 0),
            float(item[1].get("confidence") or 0.0),
            item[0],
        ),
    )[1]
    out = deepcopy(best)
    out["slot"] = slot_name
    out["presence_state"] = "PRESENT" if present else "ABSENT"
    if len(authoritative_cards) > 1:
        out.update({
            "card": UNKNOWN_CARD,
            "authoritative": False,
            "status": "CARD_CONTRADICTED",
            "contradicted_candidates": sorted(authoritative_cards),
        })
    elif not out.get("authoritative"):
        out["card"] = UNKNOWN_CARD
        out["status"] = "UNKNOWN" if present else "ABSENT"
    out["candidate_votes_across_frames"] = dict(sorted(candidates.items()))
    return out


def _board_record(frames: Sequence[FrameResult]) -> Dict[str, Any]:
    slots = [_best_slot_record(frames, name) for name in BOARD_SLOT_NAMES]
    physical_count = 0
    for index, row in enumerate(slots, start=1):
        if row.get("presence_state") == "PRESENT":
            physical_count = index
    physical_street = (
        "river" if physical_count >= 5 else "turn" if physical_count >= 4 else "flop" if physical_count >= 3 else "preflop"
    )
    return {
        "slots": slots,
        "flop": [row["card"] for row in slots[:3]] if physical_count >= 3 else [],
        "turn": slots[3]["card"] if physical_count >= 4 else None,
        "river": slots[4]["card"] if physical_count >= 5 else None,
        "physical_card_count": physical_count,
        "physical_street": physical_street,
        "street_evidence_role": "independent_non_promoting",
        "authoritative_card_count": sum(bool(row.get("authoritative")) for row in slots),
        "unknown_present_card_count": sum(
            row.get("presence_state") == "PRESENT" and not row.get("authoritative")
            for row in slots
        ),
    }


def _canonical_semantic(row: Mapping[str, Any]) -> str:
    raw = str(
        row.get("semantic_action")
        or row.get("canonical_action")
        or row.get("action")
        or row.get("event_type")
        or ""
    ).strip().upper().replace(" ", "_")
    aliases = {
        "FOLDS": "FOLD",
        "CHECKS": "CHECK",
        "CALLS": "CALL",
        "BETS": "BET",
        "RAISES": "RAISE_TO",
        "RAISES_TO": "RAISE_TO",
        "CALLS_ALL_IN": "CALL_ALL_IN",
        "BETS_ALL_IN": "BET_ALL_IN",
        "RAISES_TO_ALL_IN": "RAISE_TO_ALL_IN",
    }
    return aliases.get(raw, raw)


def _event_occurrence_ids(row: Mapping[str, Any]) -> frozenset[str]:
    """Collect stable source occurrence identities without guessing one."""

    fields = {
        "occurrence_id",
        "message_occurrence_id",
        "source_occurrence_id",
        "candidate_id",
        "source_event_id",
        "stable_event_id",
    }
    nested_fields = {
        "source",
        "source_action_evidence",
        "raw_evidence",
    }
    found: set[str] = set()

    def visit(value: Mapping[str, Any], depth: int) -> None:
        for key in fields:
            token = str(value.get(key) or "").strip()
            if token:
                found.add(token)
        if depth >= 2:
            return
        for key in nested_fields:
            nested = value.get(key)
            if isinstance(nested, Mapping):
                visit(nested, depth + 1)

    visit(row, 0)
    return frozenset(found)


def _contradicted_chat_occurrence_ids(row: Mapping[str, Any]) -> frozenset[str]:
    """Return only the chat occurrence explicitly rejected for this slot."""

    chat_hint = row.get("chat_hint")
    if not isinstance(chat_hint, Mapping) or str(
        chat_hint.get("status") or ""
    ).upper() != "CONTRADICTION":
        return frozenset()
    source = chat_hint.get("source")
    if not isinstance(source, Mapping):
        return frozenset()
    return _event_occurrence_ids(source)


def _event_amount_identity(row: Mapping[str, Any], semantic: str) -> int | None:
    if semantic in {"FOLD", "CHECK"}:
        return None
    if semantic in {"RAISE_TO", "RAISE_TO_ALL_IN"}:
        candidates = (
            row.get("total_street_contribution"),
            row.get("raise_to"),
            row.get("amount"),
        )
    else:
        candidates = (
            row.get("incremental_amount"),
            row.get("incremental_delta"),
            row.get("amount"),
        )
    return next(
        (value for raw in candidates if (value := _safe_int(raw)) is not None),
        None,
    )


def _event_actor_identity(row: Mapping[str, Any]) -> tuple[str, Any]:
    seat = _safe_int(row.get("actor_seat"))
    return ("seat", seat) if seat is not None else ("actor", _actor(row))


def _event_match_reason(
    primary: Mapping[str, Any], legacy: Mapping[str, Any]
) -> str | None:
    primary_occurrences = _event_occurrence_ids(primary)
    legacy_occurrences = _event_occurrence_ids(legacy)
    if primary_occurrences and primary_occurrences & legacy_occurrences:
        return "SAME_SOURCE_OCCURRENCE"
    contradicted_occurrences = _contradicted_chat_occurrence_ids(primary)
    if contradicted_occurrences and contradicted_occurrences & legacy_occurrences:
        return "CONTRADICTED_SOURCE_OCCURRENCE"
    primary_semantic = _canonical_semantic(primary)
    legacy_semantic = _canonical_semantic(legacy)
    if (
        primary_semantic
        and primary_semantic == legacy_semantic
        and _event_actor_identity(primary) == _event_actor_identity(legacy)
        and _event_amount_identity(primary, primary_semantic)
        == _event_amount_identity(legacy, legacy_semantic)
    ):
        return "SAME_CANONICAL_ACTION"
    return None


def _overlay_primary_events(
    legacy: Sequence[Mapping[str, Any]],
    primary: Sequence[Mapping[str, Any]],
    *,
    retain_unmatched_legacy: bool = True,
) -> List[Dict[str, Any]]:
    """Overlay stronger primary evidence without deleting an untouched suffix."""

    legacy_rows = [dict(row) for row in legacy]
    primary_rows = [dict(row) for row in primary]
    used_legacy: set[int] = set()
    match_by_primary: dict[int, tuple[int, str]] = {}
    for primary_index, primary_row in enumerate(primary_rows):
        matches = [
            (legacy_index, reason)
            for legacy_index, legacy_row in enumerate(legacy_rows)
            if legacy_index not in used_legacy
            and (reason := _event_match_reason(primary_row, legacy_row)) is not None
        ]
        occurrence_matches = [
            match for match in matches if match[1] == "SAME_SOURCE_OCCURRENCE"
        ]
        contradicted_matches = [
            match
            for match in matches
            if match[1] == "CONTRADICTED_SOURCE_OCCURRENCE"
        ]
        selected = (
            occurrence_matches[0]
            if len(occurrence_matches) == 1
            else contradicted_matches[0]
            if not occurrence_matches and len(contradicted_matches) == 1
            else matches[0]
            if len(matches) == 1
            else None
        )
        if selected is None:
            continue
        legacy_index, reason = selected
        used_legacy.add(legacy_index)
        match_by_primary[primary_index] = (legacy_index, reason)

    merged: list[dict[str, Any]] = []
    emitted_legacy: set[int] = set()
    legacy_cursor = 0
    for primary_index, primary_row in enumerate(primary_rows):
        match = match_by_primary.get(primary_index)
        if match is not None:
            legacy_index, reason = match
            if legacy_index >= legacy_cursor:
                if retain_unmatched_legacy:
                    for index in range(legacy_cursor, legacy_index):
                        if index in used_legacy or index in emitted_legacy:
                            continue
                        retained = dict(legacy_rows[index])
                        retained.setdefault(
                            "canonical_reconciliation",
                            {
                                "selected_source": "legacy_canonical_stream",
                                "matched": False,
                            },
                        )
                        merged.append(retained)
                        emitted_legacy.add(index)
                legacy_cursor = legacy_index + 1
            selected = dict(primary_row)
            selected["canonical_reconciliation"] = {
                "selected_source": "primary_betting_events",
                "matched": True,
                "match_reason": reason,
                "superseded_legacy_event": deepcopy(legacy_rows[legacy_index]),
            }
            merged.append(selected)
            emitted_legacy.add(legacy_index)
        else:
            inserted = dict(primary_row)
            inserted["canonical_reconciliation"] = {
                "selected_source": "primary_betting_events",
                "matched": False,
                "disposition": "INSERTED_PROVEN_ACTION",
            }
            merged.append(inserted)

    # Unmatched legacy evidence is never discarded.  In the ordinary partial
    # primary case this is exactly the untouched suffix; if old occurrences
    # were themselves misordered, they follow the rules-validated primary
    # sequence instead of forcing that sequence back into the old order.
    if retain_unmatched_legacy:
        for legacy_index, legacy_row in enumerate(legacy_rows):
            if legacy_index in used_legacy or legacy_index in emitted_legacy:
                continue
            retained = dict(legacy_row)
            retained.setdefault(
                "canonical_reconciliation",
                {"selected_source": "legacy_canonical_stream", "matched": False},
            )
            merged.append(retained)
    return merged


def _event_groups(hand: Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    primary = [
        dict(row)
        for row in hand.get("primary_betting_events") or []
        if isinstance(row, Mapping)
        and str(row.get("status") or "SUPPORTED").upper()
        in {"SUPPORTED", "DERIVED"}
        and str(row.get("provenance_status") or "").upper()
        not in {"CONTRADICTED", "REJECTED_ILLEGAL", "UNRESOLVED"}
    ]
    completion = (
        (hand.get("primary_betting_report") or {}).get(
            "betting_round_completion_audit"
        )
        if isinstance(hand.get("primary_betting_report"), Mapping)
        else {}
    )
    completion = completion if isinstance(completion, Mapping) else {}

    def street_events(street: str) -> List[Dict[str, Any]]:
        primary_rows = [
            row
            for row in primary
            if str(row.get("street") or "preflop") == street
        ]
        street_completion = completion.get(street)
        street_completion = (
            street_completion
            if isinstance(street_completion, Mapping)
            else {}
        )
        complete_primary_timeline = bool(
            primary_rows
            and street_completion.get("round_closed")
            and not list(street_completion.get("remaining_blockers") or [])
        )
        return _overlay_primary_events(
            [
                dict(row)
                for row in hand.get(f"{street}_events") or []
                if isinstance(row, Mapping)
            ],
            primary_rows,
            retain_unmatched_legacy=not complete_primary_timeline,
        )

    groups = {
        street: street_events(street)
        for street in ("preflop", "flop", "turn", "river")
    }
    # A stable occurrence belongs to one physical action.  If PRIMARY has
    # already bound it to a canonical street, a stale legacy copy on another
    # street is an exact duplicate, not a second poker action.
    primary_occurrences = {
        occurrence
        for row in primary
        for occurrence in _event_occurrence_ids(row)
    }
    for street, rows in groups.items():
        groups[street] = [
            row
            for row in rows
            if not (
                str(
                    (row.get("canonical_reconciliation") or {}).get(
                        "selected_source"
                    )
                    or ""
                )
                == "legacy_canonical_stream"
                and bool(_event_occurrence_ids(row) & primary_occurrences)
            )
        ]
    return groups


def _shown_card_records(
    hand: Mapping[str, Any], frames: Sequence[FrameResult]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    seat_map = {int(seat): str(player) for seat, player in dict(hand.get("seat_map") or {}).items()}
    participants = {
        str(player)
        for player in list(hand.get("active_players_at_hand_start") or seat_map.values())
        if str(player).strip()
    }
    groups = _event_groups(hand)
    folded = {
        _actor(event)
        for rows in groups.values()
        for event in rows
        if str(event.get("semantic_action") or event.get("event_type") or "").upper() in {"FOLD", "FOLDS"}
        and _actor(event)
    }
    by_seat: Dict[int, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for frame in frames:
        for shown in frame.shown_cards:
            by_seat[int(shown.seat_no)].append(
                (int(frame.parser_meta.frame_index), shown.model_dump())
            )
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for seat_no, observations in sorted(by_seat.items()):
        player = seat_map.get(seat_no)
        latest = max(
            observations,
            key=lambda item: (
                bool(item[1].get("authoritative")),
                float(item[1].get("confidence") or 0.0),
                item[0],
            ),
        )[1]
        row = {
            "seat_no": seat_no,
            "player": player,
            "raw_player_evidence": latest.get("player"),
            "show_type": (
                "SHOWDOWN_CARDS"
                if str(latest.get("source_type") or "") == "showdown"
                else "VOLUNTARY_SHOWN_CARDS"
            ),
            "cards": [str(card) for card in list(latest.get("cards_parsed") or [])],
            "card_slots": deepcopy(list(latest.get("card_slots") or [])),
            "confidence": float(latest.get("confidence") or 0.0),
            "source": latest.get("source"),
            "source_frames": sorted({frame for frame, _row in observations}),
            "trigger": latest.get("trigger"),
            "authoritative": bool(latest.get("authoritative")),
        }
        if not player or player not in participants:
            row["rejection_reason"] = "seat_not_in_frozen_hand_participants"
            rejected.append(row)
        elif player in folded:
            row["rejection_reason"] = "folded_player_card_noise"
            rejected.append(row)
        else:
            accepted.append(row)
    return accepted, rejected


def validate_card_uniqueness(hand: Dict[str, Any]) -> Dict[str, Any]:
    locations: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for slot in list((hand.get("board") or {}).get("slots") or []):
        if slot.get("authoritative") and str(slot.get("card") or "") != UNKNOWN_CARD:
            locations[str(slot["card"])].append(slot)
    for shown in list(hand.get("shown_cards") or []):
        for slot in list(shown.get("card_slots") or []):
            if slot.get("authoritative") and str(slot.get("card") or "") != UNKNOWN_CARD:
                locations[str(slot["card"])].append(slot)
    contradictions = []
    for card, slots in sorted(locations.items()):
        if len(slots) <= 1:
            continue
        contradictions.append({
            "code": "duplicate_physical_card",
            "card": card,
            "locations": [str(slot.get("slot")) for slot in slots],
        })
        for slot in slots:
            slot["recognized_candidate"] = card
            slot["card"] = UNKNOWN_CARD
            slot["authoritative"] = False
            slot["status"] = "CARD_CONTRADICTED"
    board = hand.get("board") or {}
    slots = list(board.get("slots") or [])
    if slots:
        physical_count = int(board.get("physical_card_count") or 0)
        board["flop"] = [row["card"] for row in slots[:3]] if physical_count >= 3 else []
        board["turn"] = slots[3]["card"] if physical_count >= 4 else None
        board["river"] = slots[4]["card"] if physical_count >= 5 else None
        board["authoritative_card_count"] = sum(bool(row.get("authoritative")) for row in slots)
        board["unknown_present_card_count"] = sum(
            row.get("presence_state") == "PRESENT" and not row.get("authoritative")
            for row in slots
        )
    for shown in list(hand.get("shown_cards") or []):
        shown["cards"] = [str(slot.get("card") or UNKNOWN_CARD) for slot in shown.get("card_slots") or []]
        shown["authoritative"] = bool(
            len(shown.get("card_slots") or []) == 2
            and all(slot.get("authoritative") for slot in shown.get("card_slots") or [])
        )
    return {
        "status": "CARD_CONTRADICTED" if contradictions else "VALID",
        "contradictions": contradictions,
        "policy": "validator_only_never_select_alternate_card",
    }


def _five_card_rank(cards: Sequence[str]) -> Tuple[int, Tuple[int, ...]]:
    values = sorted((_RANK_VALUE[card[0]] for card in cards), reverse=True)
    counts = Counter(values)
    groups = sorted(((count, value) for value, count in counts.items()), reverse=True)
    suits = [card[1] for card in cards]
    unique = sorted(set(values), reverse=True)
    if 14 in unique:
        unique.append(1)
    straight_high = next(
        (unique[index] for index in range(len(unique) - 4) if unique[index:index + 5] == list(range(unique[index], unique[index] - 5, -1))),
        None,
    )
    flush = len(set(suits)) == 1
    if straight_high is not None and flush:
        return 8, (straight_high,)
    if groups[0][0] == 4:
        return 7, (groups[0][1], max(value for value in values if value != groups[0][1]))
    trips = sorted((value for value, count in counts.items() if count == 3), reverse=True)
    pairs = sorted((value for value, count in counts.items() if count >= 2), reverse=True)
    if trips and [value for value in pairs if value != trips[0]]:
        return 6, (trips[0], max(value for value in pairs if value != trips[0]))
    if flush:
        return 5, tuple(values)
    if straight_high is not None:
        return 4, (straight_high,)
    if trips:
        kickers = sorted((value for value in values if value != trips[0]), reverse=True)[:2]
        return 3, (trips[0], *kickers)
    exact_pairs = sorted((value for value, count in counts.items() if count == 2), reverse=True)
    if len(exact_pairs) >= 2:
        kicker = max(value for value in values if value not in exact_pairs[:2])
        return 2, (exact_pairs[0], exact_pairs[1], kicker)
    if exact_pairs:
        kickers = sorted((value for value in values if value != exact_pairs[0]), reverse=True)[:3]
        return 1, (exact_pairs[0], *kickers)
    return 0, tuple(values)


def _best_hand_rank(cards: Sequence[str]) -> Tuple[int, Tuple[int, ...]]:
    return max(_five_card_rank(combo) for combo in combinations(cards, 5))


def showdown_rank_diagnostic(hand: Mapping[str, Any]) -> Dict[str, Any]:
    board = [
        str(slot.get("card"))
        for slot in list((hand.get("board") or {}).get("slots") or [])
        if slot.get("authoritative")
    ]
    if len(board) != 5:
        return {"status": "NOT_APPLICABLE_INCOMPLETE_BOARD", "players": []}
    players = []
    for shown in list(hand.get("shown_cards") or []):
        cards = [
            str(slot.get("card"))
            for slot in list(shown.get("card_slots") or [])
            if slot.get("authoritative")
        ]
        if len(cards) != 2:
            continue
        rank = _best_hand_rank(board + cards)
        players.append({
            "player": shown.get("player"),
            "rank_value": [rank[0], list(rank[1])],
            "hand_class": _HAND_RANK_NAMES[rank[0]],
        })
    return {
        "status": "VALIDATED_FROM_AUTHORITATIVE_CARDS" if players else "NOT_APPLICABLE_NO_COMPLETE_HOLE_CARDS",
        "players": players,
        "policy": "diagnostic_only_never_creates_or_rewrites_cards",
    }


def _hand_end(hand: Mapping[str, Any]) -> Dict[str, Any]:
    lifecycle = dict(hand.get("lifecycle") or {})
    closed = bool(lifecycle.get("hand_closed"))
    has_result = bool(hand.get("winner_events") or hand.get("uncalled_bet_returned_events"))
    boundary = str(lifecycle.get("closed_by") or "") in {
        "authoritative_epoch_transition", "next_hand", "next_hand_start", "end_of_stream"
    }
    lifecycle_gate = dict(
        (hand.get("primary_betting_report") or {}).get("lifecycle_gate") or {}
    )
    betting_allowed = bool(lifecycle_gate.get("hand_end_allowed", True))
    status = (
        "HAND_END_BLOCKED_REQUIRED_ACTION"
        if closed and not betting_allowed
        else "HAND_END_CONFIRMED"
        if closed and has_result
        else "HAND_END_BOUNDARY_CONFIRMED"
        if closed and boundary
        else "HAND_END_PARTIAL"
    )
    return {
        "status": status,
        "closed_by": lifecycle.get("closed_by"),
        "result_seen": has_result,
        "next_boundary_seen": boundary,
        "settlement_invented": False,
        "canonical": bool(closed and betting_allowed),
        "betting_round_gate": lifecycle_gate,
    }


def build_settlement_record(hand: Mapping[str, Any]) -> Dict[str, Any]:
    """Project observed settlement rows into the current epoch only.

    The chat tail can repeat a prior payout for several frames after a new
    epoch starts.  The existing ledger projection already classifies those as
    REJECTED_WRONG_HAND.  Keep them as diagnostics, never as rendered wins.
    """
    projection = project_primary_ledger_events(hand)
    rows = [
        dict(row)
        for row in list(projection.get("settlement_projection") or [])
        if isinstance(row, Mapping)
    ]
    current: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        event_id = str(row.get("settlement_event_id") or row.get("occurrence_id") or "")
        if str(row.get("temporal_binding") or "") != "CURRENT_EPOCH":
            rejected.append(row)
            continue
        if event_id and event_id in seen:
            continue
        if event_id:
            seen.add(event_id)
        current.append({
            "event_id": event_id or None,
            "event_type": row.get("event_type"),
            "actor": row.get("actor"),
            "seat_no": row.get("seat"),
            "amount": _safe_int(row.get("resolved_amount")),
            "pot_type": (
                "side" if "side" in str(row.get("event_type") or "").lower() else "main"
            ),
            "source_frame_index": row.get("source_frame_index"),
            "source_text": row.get("raw_source_text"),
            "settlement_status": row.get("settlement_status"),
            "validation_status": row.get("validation_status"),
            "validation_reason": row.get("reason"),
            "source": "primary_ledger_settlement_projection",
        })
    payout_candidates = [
        row
        for row in current
        if str(row.get("event_type") or "")
        in {
            "collected_main_pot", "collected_main_pot_with_hand",
            "collected_side_pot", "wins_main_pot", "wins_side_pot",
        }
    ]
    payouts = [
        row
        for row in payout_candidates
        if str(row.get("settlement_status") or "") == "APPLIED"
        or str(row.get("validation_status") or "") == "SUPPORTED"
    ]
    return_candidates = [
        row for row in current if str(row.get("event_type") or "") == "uncalled_bet_returned"
    ]
    returns = [
        row
        for row in return_candidates
        if str(row.get("settlement_status") or "") == "APPLIED"
        or str(row.get("validation_status") or "") == "SUPPORTED"
    ]
    rejected_current = [
        row
        for row in current
        if row not in payouts and row not in returns
    ]
    payout_amounts = [row.get("amount") for row in payouts]
    observed_total = (
        sum(int(value) for value in payout_amounts)
        if payouts and all(value is not None for value in payout_amounts)
        else None
    )
    return {
        "payouts": payouts,
        "uncalled_returns": returns,
        "observed_payout_total": observed_total,
        "status": (
            "SETTLEMENT_OBSERVED"
            if payouts and all(row.get("validation_status") == "SUPPORTED" for row in payouts)
            else "SETTLEMENT_OBSERVED_LEDGER_UNRESOLVED"
            if payout_candidates
            else "SETTLEMENT_UNKNOWN"
        ),
        "rejected_current_epoch_rows": rejected_current,
        "rejected_wrong_hand_or_noncurrent_rows": rejected,
        "source": projection.get("authoritative_source"),
        "invented": False,
    }


def build_semantic_hand_hash(hand: Mapping[str, Any]) -> str:
    payload = {
        "identity": hand.get("identity"),
        "table": hand.get("table"),
        "starting_stacks": hand.get("starting_stacks"),
        "forced_bets": hand.get("canonical_forced_bets") or hand.get("forced_bets"),
        "actions_by_street": hand.get("actions_by_street"),
        "board": hand.get("board"),
        "shown_cards": hand.get("shown_cards"),
        "settlement": hand.get("settlement"),
        "winner_events": hand.get("winner_events"),
        "hand_end": hand.get("hand_end"),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _carry_forward_all_in_lock_streets(hand: Dict[str, Any]) -> None:
    """Materialize no-action runout streets after a proven all-in lock.

    The last physical board card can share the hand's terminal boundary frame
    and therefore be absent from the primary action window.  Once the rules
    state has an all-in lock, later board streets require no hypotheses or
    betting actions; carrying that closed state forward is deterministic.
    """

    report = hand.get("primary_betting_report")
    board = hand.get("board")
    if not isinstance(report, dict) or not isinstance(board, Mapping):
        return
    slots = {
        str(row.get("slot") or ""): row
        for row in list(board.get("slots") or [])
        if isinstance(row, Mapping)
    }
    physically_present = {
        "flop": all(
            str((slots.get(name) or {}).get("presence_state") or "")
            == "PRESENT"
            for name in ("FLOP_1", "FLOP_2", "FLOP_3")
        ),
        "turn": str((slots.get("TURN") or {}).get("presence_state") or "")
        == "PRESENT",
        "river": str((slots.get("RIVER") or {}).get("presence_state") or "")
        == "PRESENT",
    }
    starts = report.setdefault("street_start_states", {})
    audit = report.setdefault("betting_round_completion_audit", {})
    lock_seen = False
    previous_street = "preflop"
    added = 0
    for street in ("preflop", "flop", "turn", "river"):
        state = starts.get(street)
        if isinstance(state, Mapping) and bool(state.get("all_in_lock")):
            lock_seen = True
        if street == "preflop":
            continue
        if not physically_present[street]:
            continue
        if not isinstance(state, Mapping) and lock_seen:
            starts[street] = {
                "street": street,
                "first_actor": None,
                "active_actors": [],
                "eligible_actors": [],
                "all_in_lock": True,
                "source": "PHYSICAL_BOARD_AFTER_PROVEN_ALL_IN_LOCK",
            }
            audit[street] = {
                "starting_active_actors": [],
                "starting_eligible_actors": [],
                "first_expected_actor": None,
                "first_actor": None,
                "all_in_lock": True,
                "reached": True,
                "observed_actions": [],
                "missing_mandatory_slots": [],
                "missing_slots_created": 0,
                "missing_slots_resolved": 0,
                "pending_responders_final": [],
                "round_closed": True,
                "canonical_street_transition": {
                    "from": previous_street,
                    "to": street,
                    "reason": "physical_board_after_proven_all_in_lock",
                },
                "canonical_transition_validated": True,
                "remaining_blockers": [],
                "validation_status": "VALIDATED_ALL_IN_LOCK",
            }
            added += 1
        previous_street = street
    if added:
        report["street_transitions_applied"] = int(
            report.get("street_transitions_applied") or 0
        ) + added
        final = report.get("final_state")
        if isinstance(final, dict):
            final["street"] = next(
                (
                    street
                    for street in ("river", "turn", "flop")
                    if physically_present[street]
                ),
                final.get("street"),
            )
            final["closed"] = True
            final["all_in_lock"] = True


def enrich_complete_hand_records(
    hands: Sequence[Dict[str, Any]],
    frame_results: Sequence[FrameResult],
    *,
    authoritative_epochs: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    identity_report = canonicalize_cross_hand_identities(hands)
    ranges = _epoch_ranges(authoritative_epochs)
    report_rows = []
    for index, hand in enumerate(hands, start=1):
        canonical_start = publish_canonical_hand_start_state(hand)
        frames = _frames_for_hand(
            hand, frame_results, ranges, only_hand=len(hands) == 1
        )
        hand_number = _room_hand_number(frames)
        board = _board_record(frames)
        shown, rejected_shown = _shown_card_records(hand, frames)
        hand["record_schema_version"] = "authoritative-hand-record.v1"
        hand["local_hand_index"] = index
        hand["room_hand_number"] = hand_number.get("value")
        hand["identity"] = {
            "authoritative_epoch_id": hand.get("authoritative_epoch_id"),
            "room_hand_number": hand_number,
            "local_hand_index": index,
        }
        hand["table"] = {
            "room": str(hand.get("source") or "PokerDom"),
            "table_size": len(hand.get("seat_map") or {}),
            "button_seat": hand.get("button_seat"),
            "seat_map": deepcopy(dict(hand.get("seat_map") or {})),
            "canonical_nickname_policy": "full_frozen_identity_no_abbreviation",
        }
        hand["final_authoritative_start_state"] = {
            "canonical_start_state_fingerprint": canonical_start.get("fingerprint"),
            "starting_stacks_pre_forced": deepcopy(
                canonical_start.get("starting_stacks_pre_forced") or {}
            ),
            "forced_bets": deepcopy(canonical_start.get("forced_bets") or []),
            "ante": deepcopy(canonical_start.get("ante") or {}),
            "small_blind": deepcopy(canonical_start.get("small_blind") or {}),
            "big_blind": deepcopy(canonical_start.get("big_blind") or {}),
        }
        hand["stack_records"] = [
            {
                "seat_no": int(seat),
                "player": player,
                "starting_stack": (
                    canonical_start.get("starting_stacks_pre_forced") or {}
                ).get(player),
                "status": "AUTHORITATIVE" if (
                    canonical_start.get("starting_stacks_pre_forced") or {}
                ).get(player) is not None else "UNKNOWN",
                "source": "canonical_hand_start_state",
            }
            for seat, player in sorted(
                ((int(seat), str(player)) for seat, player in dict(hand.get("seat_map") or {}).items())
            )
        ]
        hand["actions_by_street"] = _event_groups(hand)
        hand["board"] = board
        _carry_forward_all_in_lock_streets(hand)
        hand["shown_cards"] = shown
        hand["rejected_shown_card_evidence"] = rejected_shown
        hand["settlement"] = build_settlement_record(hand)
        authoritative_projection = attach_authoritative_hand_events_shadow(hand)
        hand["canonical_forced_bets"] = [
            deepcopy(row)
            for row in list(authoritative_projection.get("events") or [])
            if isinstance(row, Mapping) and row.get("category") == "FORCED_BET"
        ]
        hand["hand_end"] = _hand_end(hand)
        card_validation = validate_card_uniqueness(hand)
        hand["card_validation"] = card_validation
        hand["showdown_rank_validation"] = showdown_rank_diagnostic(hand)
        unresolved = [deepcopy(row) for row in list(hand.get("unresolved_items") or [])]
        for slot in list(
            (hand.get("primary_betting_report") or {}).get(
                "mandatory_missing_action_slots"
            )
            or []
        ):
            if not isinstance(slot, Mapping) or not bool(slot.get("blocker")):
                continue
            unresolved.append(
                {
                    "kind": "mandatory_required_action_blocker",
                    "field": "betting_action",
                    "street": slot.get("street"),
                    "actor": slot.get("actor"),
                    "seat": slot.get("seat"),
                    "status": slot.get("provenance") or "UNRESOLVED",
                    "reason": (
                        "required expected-actor response is unresolved; "
                        "street/HAND_END canonical progression blocked"
                    ),
                    "legal_action_hypotheses": deepcopy(
                        list(slot.get("legal_action_hypotheses") or [])
                    ),
                    "rejection_reasons": deepcopy(
                        list(slot.get("rejection_reasons") or [])
                    ),
                }
            )
        for conflict in list(
            ((hand.get("primary_betting_report") or {}).get(
                "settlement_consistency"
            ) or {}).get("conflicts")
            or []
        ):
            unresolved.append(
                {
                    "kind": "settlement_contradiction",
                    "field": "betting_action",
                    "street": conflict.get("street"),
                    "actor": conflict.get("actor"),
                    "status": "CONTRADICTED",
                    "reason": conflict.get("code"),
                    "details": deepcopy(dict(conflict)),
                }
            )
        if hand_number.get("value") is None:
            unresolved.append({"field": "room_hand_number", "reason": hand_number.get("status")})
        for slot in list(board.get("slots") or []):
            if slot.get("presence_state") == "PRESENT" and not slot.get("authoritative"):
                unresolved.append({
                    "field": f"board.{slot.get('slot')}",
                    "reason": slot.get("status") or "UNKNOWN_CARD",
                })
        for stack in hand["stack_records"]:
            if stack["starting_stack"] is None:
                unresolved.append({
                    "field": f"starting_stack.{stack['player']}",
                    "reason": "UNKNOWN_STACK",
                })
        hand["unresolved_facts"] = unresolved
        hand["semantic_hash"] = build_semantic_hand_hash(hand)
        report_rows.append({
            "local_hand_index": index,
            "authoritative_epoch_id": hand.get("authoritative_epoch_id"),
            "room_hand_number": hand.get("room_hand_number"),
            "frames_considered": len(frames),
            "authoritative_board_cards": int(board.get("authoritative_card_count") or 0),
            "unknown_board_cards": int(board.get("unknown_present_card_count") or 0),
            "authoritative_hole_cards": sum(
                sum(bool(slot.get("authoritative")) for slot in shown_row.get("card_slots") or [])
                for shown_row in shown
            ),
            "unknown_hole_cards": sum(
                sum(not bool(slot.get("authoritative")) for slot in shown_row.get("card_slots") or [])
                for shown_row in shown
            ),
            "rejected_shown_evidence": len(rejected_shown),
            "card_validation": card_validation.get("status"),
            "semantic_hash": hand["semantic_hash"],
        })
    return {
        "schema_version": "complete-hand-enrichment-report.v1",
        "identity_consensus": identity_report,
        "hands": report_rows,
        "totals": {
            "hands": len(report_rows),
            "authoritative_board_cards": sum(row["authoritative_board_cards"] for row in report_rows),
            "unknown_board_cards": sum(row["unknown_board_cards"] for row in report_rows),
            "authoritative_hole_cards": sum(row["authoritative_hole_cards"] for row in report_rows),
            "unknown_hole_cards": sum(row["unknown_hole_cards"] for row in report_rows),
        },
    }


__all__ = [
    "build_semantic_hand_hash",
    "build_settlement_record",
    "canonicalize_cross_hand_identities",
    "enrich_complete_hand_records",
    "showdown_rank_diagnostic",
    "validate_card_uniqueness",
]

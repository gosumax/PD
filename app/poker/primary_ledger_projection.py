"""Projection of accepted visual/math PRIMARY actions into chip accounting."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping, Sequence

from app.poker.canonical_hand_start import (
    canonical_forced_bets,
    get_canonical_hand_start_state,
)
from app.poker.settlement_boundary import validate_settlement_events

ACCEPTED_PRIMARY_STATUSES = {"SUPPORTED", "DERIVED"}
LEGACY_VOLUNTARY_EVENT_TYPES = {
    "folds", "checks", "calls", "calls_all_in", "bets", "raises",
    "raises_to", "raises_to_all_in", "all_in", "is_all_in",
}
MONETARY_ACTIONS = {
    "CALL", "CALL_ALL_IN", "BET", "BET_ALL_IN",
    "RAISE_TO", "RAISE_TO_ALL_IN", "ALL_IN",
}
ZERO_ACTIONS = {"FOLD", "CHECK"}
STREET_RANK = {"preflop": 0, "flop": 1, "turn": 2, "river": 3}


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def stable_primary_event_id(event: Mapping[str, Any], *, epoch_id: str) -> str:
    """Return a replay-stable identity derived only from action evidence."""

    existing = str(event.get("primary_event_id") or "").strip()
    if existing:
        return existing
    payload = {
        "epoch_id": str(epoch_id),
        "street": str(event.get("street") or "preflop").lower(),
        "seat": _safe_int(event.get("actor_seat")),
        "actor": str(event.get("actor") or ""),
        "action": str(event.get("semantic_action") or ""),
        "frame": _safe_int(event.get("source_frame_index")),
        "merge": _safe_int(event.get("merge_frame_pos")),
        "incremental": _safe_int(event.get("incremental_amount")),
        "total": _safe_int(event.get("total_street_contribution")),
        "raise_to": _safe_int(event.get("raise_to")),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:20]
    return f"primary:{digest}"


def _legacy_events(hand: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = hand.get("hh_like_canonical_order")
    if isinstance(rows, list):
        return [
            deepcopy(dict(row.get("event") or {}))
            for row in rows
            if isinstance(row, Mapping) and isinstance(row.get("event"), Mapping)
        ]
    collections = [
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
    return [deepcopy(dict(row)) for group in collections for row in group if isinstance(row, Mapping)]


def _source_position(event: Mapping[str, Any], fallback: int) -> tuple[int, int, int]:
    source = event.get("source") if isinstance(event.get("source"), Mapping) else {}
    merge = _safe_int(event.get("merge_frame_pos"))
    if merge is None:
        merge = _safe_int(source.get("merge_frame_pos"))
    frame = _safe_int(event.get("source_frame_index"))
    if frame is None:
        frame = _safe_int(source.get("source_frame_index"))
    index = _safe_int(source.get("event_index"))
    return (
        merge if merge is not None else 10**9,
        frame if frame is not None else 10**9,
        index if index is not None else fallback,
    )


def _projection_rejection(
    event: Mapping[str, Any], *, aggregate_ante_hint: int | None = None
) -> str | None:
    status = str(event.get("status") or "UNRESOLVED").upper()
    if status == "CONTRADICTED":
        return "REJECTED_CONTRADICTED"
    if status not in ACCEPTED_PRIMARY_STATUSES:
        return "REJECTED_UNRESOLVED"
    actor = str(event.get("actor") or "").strip()
    expected = str(event.get("expected_actor") or actor).strip()
    seat = _safe_int(event.get("actor_seat"))
    expected_seat = _safe_int(event.get("expected_actor_seat"))
    action = str(event.get("semantic_action") or "").upper()
    poker_math = event.get("poker_math") if isinstance(event.get("poker_math"), Mapping) else {}
    math_status = str(poker_math.get("status") or "SUPPORTED").upper()
    if not actor or expected != actor or (seat is not None and expected_seat is not None and seat != expected_seat):
        return "REJECTED_ILLEGAL"
    if action not in MONETARY_ACTIONS | ZERO_ACTIONS or math_status == "CONTRADICTED":
        return "REJECTED_ILLEGAL"
    contradiction_codes = {
        str(row.get("code") or "")
        for row in event.get("contradictions") or []
        if isinstance(row, Mapping)
    }
    source_action_evidence = (
        event.get("source_action_evidence")
        if isinstance(event.get("source_action_evidence"), Mapping)
        else {}
    )
    source_action_amount = _safe_int(source_action_evidence.get("amount"))
    source_action_type = str(
        source_action_evidence.get("event_type") or ""
    ).lower()
    resolved_increment = _safe_int(event.get("incremental_amount"))
    resolved_total = _safe_int(event.get("total_street_contribution"))
    source_amount_matches = bool(
        source_action_amount is not None
        and (
            source_action_type in {"calls", "calls_all_in"}
            and source_action_amount == resolved_increment
            or source_action_type == "bets"
            and source_action_amount == resolved_total
            or source_action_type
            in {"raises", "raises_to", "raises_to_all_in"}
            and source_action_amount == resolved_total
        )
    )
    top = _safe_int(event.get("top_live_pot_chips"))
    center = _safe_int(event.get("center_collected_pot_chips"))
    other = _safe_int(event.get("other_outstanding_bets_chips"))
    exact_source_pot_reconciled = bool(
        str(event.get("evidence_source") or "")
        == "source_numeric+exact_pot"
        and source_amount_matches
        and top is not None
        and center is not None
        and other is not None
        and resolved_total is not None
        and int(center + other + resolved_total) == int(top)
    )
    # Raw OCR may be contradicted only when an independent live-pot equation
    # supplies the reconciled amount.  A sizing-only value contradicted by
    # synchronized evidence is not ledger-grade.
    if contradiction_codes and not (
        str(event.get("evidence_source") or "").startswith("live_pot")
        and _safe_int(event.get("pot_derived_outstanding")) is not None
        or exact_source_pot_reconciled
    ):
        return "REJECTED_CONTRADICTED"
    if action in MONETARY_ACTIONS:
        incremental = _safe_int(event.get("incremental_amount"))
        total = _safe_int(event.get("total_street_contribution"))
        if incremental is None or total is None or incremental <= 0 or total < incremental:
            return "REJECTED_UNRESOLVED"
        collected = center if center is not None else aggregate_ante_hint
        # TOP is an action-local equation only when live-pot reconciliation
        # supplied the action amount.  A sizing ROI can appear one sampled
        # frame before the pot animation updates; applying a strict TOP check
        # there would reject a rules-legal, downstream-confirmed raise merely
        # because TOP was still the pre-action snapshot.
        pot_is_action_local = str(
            event.get("evidence_source") or ""
        ).startswith("live_pot")
        if (
            pot_is_action_local
            and top is not None
            and collected is not None
            and other is not None
        ):
            expected_top_after = int(collected + other + total)
            # A sampled TOP can already include a later actor from the same
            # coarse observation window, so it may exceed this action-local
            # lower bound.  It may never be smaller than the chips this event
            # claims are physically present.
            if expected_top_after > top:
                return "REJECTED_CONTRADICTED"
    return None


def project_primary_ledger_events(hand: Mapping[str, Any]) -> dict[str, Any]:
    """Build the authoritative ledger stream without reviving chat betting."""

    canonical_start = get_canonical_hand_start_state(hand)
    canonical_forced = canonical_forced_bets(hand)
    unresolved_forced_players = sorted(
        str(actor)
        for actor, contribution in dict(
            canonical_start.get("forced_contribution_by_player") or {}
        ).items()
        if contribution is None and str(actor or "").strip()
    )
    legacy = _legacy_events(hand)
    legacy_without_forced = [
        event
        for event in legacy
        if str(event.get("event_type") or "").strip().lower()
        not in {"posts_ante", "posts_small_blind", "posts_big_blind"}
    ]
    primary = [dict(row) for row in hand.get("primary_betting_events") or [] if isinstance(row, Mapping)]
    if not primary:
        return {
            "authoritative_source": "canonical_start_plus_legacy_no_primary_available",
            "events": canonical_forced + legacy_without_forced,
            "projection_table": [],
            "settlement_projection": [],
            "canonical_start_state_fingerprint": canonical_start.get("fingerprint"),
            "ledger_forced_bets": deepcopy(canonical_forced),
            "unresolved_forced_contribution_players": unresolved_forced_players,
        }

    epoch_id = str(
        hand.get("authoritative_epoch_id")
        or hand.get("epoch_id")
        or hand.get("hand_epoch_id")
        or hand.get("hand_id")
        or "unknown"
    )
    normalization = hand.get("starting_stack_normalization")
    normalization = normalization if isinstance(normalization, Mapping) else {}
    aggregate_ante_hint = _safe_int(normalization.get("displayed_ante_pool"))
    retained: list[dict[str, Any]] = []
    retained.extend(canonical_forced)
    for event in legacy_without_forced:
        # Forced money, street boundaries and settlement remain authoritative;
        # only legacy voluntary actions are removed.
        if str(event.get("event_type") or "").strip().lower() not in LEGACY_VOLUNTARY_EVENT_TYPES:
            retained.append(event)

    projected: list[dict[str, Any]] = []
    table: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ordinal, event in enumerate(primary):
        event_id = stable_primary_event_id(event, epoch_id=epoch_id)
        rejection = _projection_rejection(
            event, aggregate_ante_hint=aggregate_ante_hint
        )
        status = rejection or ("ALREADY_APPLIED" if event_id in seen else "APPLIED")
        seen.add(event_id)
        action = str(event.get("semantic_action") or "").upper()
        incremental = _safe_int(event.get("incremental_amount")) or 0
        total = _safe_int(event.get("total_street_contribution"))
        row = {
            "hand": str(hand.get("hand_id") or epoch_id),
            "primary_event_id": event_id,
            "epoch_id": epoch_id,
            "street": str(event.get("street") or "preflop").lower(),
            "seat": _safe_int(event.get("actor_seat")),
            "actor": str(event.get("actor") or ""),
            "action": action,
            "resolved_amount": (_safe_int(event.get("raise_to")) if action.startswith("RAISE_TO") else incremental),
            "incremental_delta": incremental,
            "total_street_contribution": total,
            "ledger_before": None,
            "ledger_after": None,
            "projection_status": status,
        }
        table.append(row)
        if status != "APPLIED":
            continue
        amount = _safe_int(event.get("raise_to")) if action.startswith("RAISE_TO") else incremental
        projected.append({
            "event_type": str(event.get("event_type") or "").lower(),
            "actor": event.get("actor"),
            "amount": amount,
            "street": row["street"],
            "primary": True,
            "primary_event_id": event_id,
            "epoch_id": epoch_id,
            "incremental_amount": incremental,
            "total_street_contribution": total,
            "raise_to": _safe_int(event.get("raise_to")),
            "projection_status": "APPLIED",
            "status_flag": "all_in" if action.endswith("ALL_IN") else None,
            "source": {
                "source_frame_index": _safe_int(event.get("source_frame_index")),
                "merge_frame_pos": _safe_int(event.get("merge_frame_pos")),
                "event_index": 2_000_000 + ordinal,
                "source_kind": "primary_visual_math_projection",
            },
        })

    existing_types = {
        str(event.get("event_type") or "").strip().lower() for event in retained
    }
    projected_streets = {
        str(event.get("street") or "preflop").lower() for event in projected
    }
    for street in ("flop", "turn", "river"):
        marker_type = f"street_{street}"
        if street not in projected_streets or marker_type in existing_types:
            continue
        first = min(
            (event for event in projected if event.get("street") == street),
            key=lambda event: _source_position(event, 10**9),
        )
        source = dict(first.get("source") or {})
        source["event_index"] = 1_900_000 + STREET_RANK[street]
        retained.append({
            "event_type": marker_type,
            "street": street,
            "cards": [],
            "source": source,
            "derived_from": "fresh_primary_epoch_street_observation",
        })

    settlement = validate_settlement_events(
        hand,
        retained=retained,
        projected=projected,
        primary_events=primary,
        epoch_id=epoch_id,
    )
    retained = list(settlement["events"])
    combined = retained + projected
    forced_types = {"posts_ante", "posts_small_blind", "posts_big_blind"}
    settlement_types = {
        "uncalled_bet_returned", "wins_main_pot", "collected_main_pot",
        "collected_main_pot_with_hand", "wins_side_pot", "collected_side_pot",
        "hand_finished", "hand_closed",
    }

    def ledger_order(event: Mapping[str, Any]) -> tuple[int, tuple[int, int, int]]:
        event_type = str(event.get("event_type") or "").strip().lower()
        street = str(event.get("street") or "preflop").lower()
        if event_type in forced_types:
            phase = 0
        elif event_type in settlement_types:
            phase = 90
        elif event_type.startswith("street_"):
            phase = 10 + STREET_RANK.get(event_type.removeprefix("street_"), 0) * 20
        elif bool(event.get("primary")):
            phase = 11 + STREET_RANK.get(street, 0) * 20
        else:
            phase = 80
        return phase, _source_position(event, 10**9)

    combined.sort(key=ledger_order)
    return {
        "authoritative_source": "primary_betting_events",
        "events": combined,
        "projection_table": table,
        "settlement_projection": list(settlement["settlement_projection"]),
        "canonical_start_state_fingerprint": canonical_start.get("fingerprint"),
        "ledger_forced_bets": deepcopy(canonical_forced),
        "unresolved_forced_contribution_players": unresolved_forced_players,
    }


def aggregate_ante_pool(hand: Mapping[str, Any], events: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    canonical = get_canonical_hand_start_state(hand)
    canonical_ante = canonical.get("ante")
    if isinstance(canonical_ante, Mapping):
        return {
            "ante_pool_total_chips": int(canonical_ante.get("total") or 0),
            "ante_attributed_chips": int(canonical_ante.get("attributed") or 0),
            "ante_unattributed_chips": int(canonical_ante.get("unattributed") or 0),
        }
    normalization = hand.get("starting_stack_normalization")
    normalization = normalization if isinstance(normalization, Mapping) else {}
    pool = _safe_int(normalization.get("displayed_ante_pool")) or 0
    roster = {
        str(actor).strip()
        for actor in dict(hand.get("seat_map") or {}).values()
        if str(actor or "").strip()
    }
    attributed = sum(
        max(0, _safe_int(event.get("amount")) or 0)
        for event in events
        if str(event.get("event_type") or "").lower() == "posts_ante"
        and str(event.get("actor") or "").strip()
        and (not roster or str(event.get("actor") or "").strip() in roster)
    )
    pool = max(pool, attributed)
    attributed = min(pool, attributed)
    return {
        "ante_pool_total_chips": pool,
        "ante_attributed_chips": attributed,
        "ante_unattributed_chips": pool - attributed,
    }


__all__ = [
    "ACCEPTED_PRIMARY_STATUSES", "aggregate_ante_pool",
    "project_primary_ledger_events", "stable_primary_event_id",
]

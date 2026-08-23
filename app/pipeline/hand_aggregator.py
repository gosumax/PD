"""Hand Aggregator - merges frame-level chat events into hand foundation."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from difflib import SequenceMatcher
import re
import time
from typing import Any, Dict, Iterable, List, Optional

from app.models.frame_record import FrameResult
from app.event_core import HandEpochAuthorityMode, HandEpochAuthorityStatus
from app.models.hand_record import (
    ChatEvent,
    HandRecord,
    ShowdownInfo,
    StackSnapshot,
    WinnerInfo,
)
from app.parsers.chat_parser import ChatParser
from app.pipeline.hand_assembler import HandAssembler
from app.pipeline.complete_hand_record import enrich_complete_hand_records
from app.pipeline.hand_history_renderer import render_hand_histories, render_hand_history
from app.inference.table_anchors import extract_table_anchor_stream
from app.poker.identity_continuity import resolve_multi_hand_identity_continuity
from app.poker.seat_timeline_evidence import (
    SeatTimelineMode,
    scope_seat_timeline_candidates,
)


def _event_get(event: Any, key: str, default: Any = None) -> Any:
    if isinstance(event, dict):
        return event.get(key, default)
    return getattr(event, key, default)


FORCED_BET_EVENT_TYPES = {"posts_ante", "posts_small_blind", "posts_big_blind"}
ACTION_EVENT_TYPES = {"folds", "calls", "raises_to", "checks", "bets", "is_all_in"}
PLAYER_CHIP_CHANGE_EVENT_TYPES = {
    "calls",
    "raises_to",
    "bets",
    "is_all_in",
    "uncalled_bet_returned",
    "collected_main_pot",
    "collected_side_pot",
    "collected_main_pot_with_hand",
}
RESULT_EVENT_TYPES = {
    "uncalled_bet_returned",
    "collected_main_pot",
    "collected_side_pot",
    "collected_main_pot_with_hand",
    "shows",
    "shows_hand",
    "doesnt_show_hand",
}
SEMANTIC_COLLAPSE_EVENT_TYPES = FORCED_BET_EVENT_TYPES | {
    "raises_to",
    "bets",
    "folds",
    "uncalled_bet_returned",
    "collected_main_pot",
    "collected_side_pot",
    "collected_main_pot_with_hand",
}
SHOWDOWN_PREFIX_EVENT_TYPES = set(RESULT_EVENT_TYPES)
HAND_OPENING_EVENT_TYPES = FORCED_BET_EVENT_TYPES | {
    "hand_start",
    "new_hand",
    "hole_cards_dealt",
    "ante_set",
    "blinds_set",
}
LINE_CLASS_KEYS = (
    "action_candidate",
    "street_marker_candidate",
    "winner_or_return_candidate",
    "system_noise",
    "player_chat",
    "board_or_cards_candidate",
    "unknown_noise",
)


def _safe_int(value: Any) -> Optional[int]:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def _event_type(event: Dict[str, Any]) -> str:
    return str(event.get("event_type") or "").strip().lower()


def _normalize_semantic_actor(value: Any) -> str:
    actor = str(value or "").strip().lower().replace("ё", "е").replace("с‘", "е")
    actor = actor.translate(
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
    actor = re.sub(r"[^a-zа-я0-9_.-]+", "", actor, flags=re.IGNORECASE)
    return actor


def _identity_actor_key(value: Any) -> str:
    """Normalize identity only for exact chain-anchor equality."""

    text = str(value or "").strip().casefold()
    return "".join(re.findall(r"[\w]+", text, flags=re.UNICODE))


def _alias_containment_score(actor_key: str, known_key: str) -> float:
    a = str(actor_key or "").strip()
    b = str(known_key or "").strip()
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if min(len(a), len(b)) < 4:
        return 0.0
    if a in b or b in a:
        coverage = float(min(len(a), len(b))) / float(max(len(a), len(b)))
        if coverage >= 0.45:
            return 0.90 + 0.09 * coverage
    for left, right in ((a, b), (b, a)):
        if left.startswith("q"):
            g_variant = f"g{left[1:]}"
            if g_variant in right:
                coverage = len(g_variant) / max(1, len(right))
                if coverage >= 0.45:
                    return 0.90 + 0.09 * coverage
    return 0.0


def _actors_semantically_match(actor_key: str, known_key: str) -> bool:
    a = str(actor_key or "").strip()
    b = str(known_key or "").strip()
    if not a or not b:
        return False
    if a == b:
        return True
    if _alias_containment_score(a, b) >= 0.92:
        return True
    return SequenceMatcher(a=a, b=b).ratio() >= 0.90


def _normalized_event_text(event: Dict[str, Any]) -> str:
    return str(event.get("normalized_line") or event.get("raw_line") or "").strip().lower()


class HandAggregator:
    """Aggregates multiple frame results into a stable hand record."""

    def __init__(self) -> None:
        self.chat_parser = ChatParser()
        self.hand_assembler = HandAssembler()
        self._identity_binding_report: Dict[str, Any] = {}
        self._identity_continuity_report: Dict[str, Any] = {}
        self._stack_aggregation_diagnostics: Dict[str, Any] = {}
        self._epoch_membership_report: Dict[str, Any] = {}

    @staticmethod
    def _authoritative_identity_roster(
        preferred: Dict[str, Any],
    ) -> Dict[int, str]:
        """Return the complete reconciled identity roster for one epoch.

        In conditional snapshot mode ``roster`` is intentionally only a patch
        of values that changed production state.  Identity binding needs the
        complete current-epoch view, which is retained in per-seat provenance
        as the reconciled ``effective`` value.
        """

        roster = {
            int(seat): str(player).strip()
            for seat, player in dict(preferred.get("roster") or {}).items()
            if _safe_int(seat) is not None and str(player or "").strip()
        }
        roster.update({
            int(seat): str(player).strip()
            for seat, player in dict(
                preferred.get("authoritative_roster") or {}
            ).items()
            if _safe_int(seat) is not None and str(player or "").strip()
        })
        for raw_seat, raw_identity in dict(
            preferred.get("identity_by_seat") or {}
        ).items():
            seat = _safe_int(raw_seat)
            detail = (
                dict(raw_identity)
                if isinstance(raw_identity, dict)
                else {"actor": raw_identity, "status": "RESOLVED"}
            )
            if (
                seat is not None
                and str(detail.get("status") or "RESOLVED").upper() == "RESOLVED"
                and str(detail.get("actor") or "").strip()
            ):
                roster[int(seat)] = str(detail["actor"]).strip()
        for raw_seat, raw_provenance in dict(
            preferred.get("provenance") or {}
        ).items():
            seat = _safe_int(raw_seat)
            if seat is None:
                continue
            detail = dict(raw_provenance or {})
            effective = dict(detail.get("effective") or {})
            if effective.get("occupied") is False:
                roster.pop(int(seat), None)
                continue
            player = str(effective.get("nickname") or "").strip()
            if player:
                roster[int(seat)] = player
        return roster

    @staticmethod
    def _trusted_identity_chain_anchors(
        supplied_epoch_values: Dict[str, Dict[str, Any]],
    ) -> Dict[tuple[str, int, str, str], List[str]]:
        """Return only existing production-authoritative identity contracts.

        A plain ``roster`` value is deliberately insufficient: conditional
        snapshots can retain local fallback nicknames there.  Trusted anchors
        are limited to an explicit authoritative roster, an explicit
        authoritative identity provenance, or reconciled snapshot identity
        whose effective nickname source is already high-confidence.
        """

        anchors: Dict[tuple[str, int, str, str], List[str]] = {}

        def add(
            epoch_id: str,
            seat: int,
            actor: Any,
            source_identity: str,
            provenance: str,
        ) -> None:
            actor_key = _identity_actor_key(actor)
            if not actor_key:
                return
            key = (epoch_id, int(seat), actor_key, source_identity)
            rows = anchors.setdefault(key, [])
            if provenance not in rows:
                rows.append(provenance)

        trusted_identity_provenance = {
            "AUTHORITATIVE_CURRENT_EPOCH_ROSTER",
            "HAND_START_SNAPSHOT_FROZEN_ROSTER",
        }
        for epoch_id, raw_values in supplied_epoch_values.items():
            values = dict(raw_values or {})
            source_identity = str(
                values.get("source_identity") or "PokerDom:current-table"
            ).strip()
            identity_by_seat = dict(values.get("identity_by_seat") or {})

            for raw_seat, raw_actor in dict(
                values.get("authoritative_roster") or {}
            ).items():
                seat = _safe_int(raw_seat)
                if seat is None:
                    continue
                identity = identity_by_seat.get(raw_seat)
                if identity is None:
                    identity = identity_by_seat.get(int(seat))
                identity_detail = (
                    dict(identity) if isinstance(identity, dict) else {}
                )
                if str(identity_detail.get("provenance") or "").upper().startswith(
                    "DERIVED_"
                ):
                    continue
                add(
                    str(epoch_id),
                    int(seat),
                    raw_actor,
                    source_identity,
                    "AUTHORITATIVE_ROSTER",
                )

            for raw_seat, raw_identity in identity_by_seat.items():
                seat = _safe_int(raw_seat)
                identity = (
                    dict(raw_identity)
                    if isinstance(raw_identity, dict)
                    else {"actor": raw_identity, "status": "RESOLVED"}
                )
                provenance = str(identity.get("provenance") or "").upper()
                if (
                    seat is None
                    or str(identity.get("status") or "RESOLVED").upper()
                    != "RESOLVED"
                    or provenance not in trusted_identity_provenance
                ):
                    continue
                add(
                    str(epoch_id),
                    int(seat),
                    identity.get("actor"),
                    source_identity,
                    provenance,
                )

            for raw_seat, raw_provenance in dict(
                values.get("provenance") or {}
            ).items():
                seat = _safe_int(raw_seat)
                if seat is None:
                    continue
                effective = dict(dict(raw_provenance or {}).get("effective") or {})
                nickname_source = str(
                    effective.get("nickname_source") or ""
                ).strip().upper()
                if not nickname_source.endswith("_HIGH_CONFIDENCE"):
                    continue
                add(
                    str(epoch_id),
                    int(seat),
                    effective.get("nickname"),
                    source_identity,
                    nickname_source,
                )
        return anchors

    def _resolve_epoch_identity_continuity(
        self,
        frame_results: List[FrameResult],
        *,
        authoritative_epochs: Iterable[Dict[str, Any]],
        epoch_production_values: Optional[Dict[str, Dict[str, Any]]],
    ) -> Dict[str, Dict[str, Any]]:
        """Build current/same-hand identity evidence, then bridge safe gaps."""

        epoch_rows = list(authoritative_epochs or [])
        supplied_epoch_values: Dict[str, Dict[str, Any]] = {
            str(epoch): deepcopy(dict(values or {}))
            for epoch, values in dict(epoch_production_values or {}).items()
        }
        had_supplied_epoch_values = bool(supplied_epoch_values)
        for epoch in epoch_rows:
            epoch_id = str(epoch.get("epoch_id") or "").strip()
            if not epoch_id:
                continue
            source_identity = self._epoch_source_identity(epoch)
            if not source_identity and epoch_id not in supplied_epoch_values:
                continue
            values = supplied_epoch_values.setdefault(epoch_id, {})
            if source_identity:
                values.setdefault("source_identity", source_identity)
        trusted_chain_anchors = self._trusted_identity_chain_anchors(
            supplied_epoch_values
        )
        epoch_values = {
            epoch: deepcopy(values) for epoch, values in supplied_epoch_values.items()
        }
        for epoch in epoch_rows:
            epoch_id = str(epoch.get("epoch_id") or "").strip()
            if epoch_id:
                # Cache-only/API-off production still has authoritative epoch
                # boundaries and current-hand seat observations.  Seed an
                # empty value record so the identity layer can derive from
                # those local observations instead of becoming not-applicable
                # merely because no remote snapshot manager exists.
                epoch_values.setdefault(epoch_id, {})
        report: Dict[str, Any] = {
            "schema_version": "identity-continuity.v1",
            "status": "not_applicable_no_authoritative_epochs",
            "application_mode": "NOT_APPLICABLE",
            "same_hand_stable_identities": 0,
            "same_hand_candidate_rows": [],
            "shadow_identity_candidates_not_applied": 0,
            "derived_identity_candidates_total": 0,
            "derived_identity_candidates_applied": 0,
            "derived_identity_candidates_shadow_only": 0,
            "derived_identity_candidates_blocked_no_chain_anchor": 0,
            "derived_identity_candidates_blocked_transition": 0,
            "derived_identity_candidates_blocked_conflict": 0,
            "derived_identity_candidates_blocked_source_change": 0,
            "applied_identity_rows": [],
            "shadow_identity_rows": [],
        }
        if not epoch_rows:
            self._identity_continuity_report = report
            return epoch_values

        ranges: List[tuple[str, int, Optional[int]]] = []
        for epoch in epoch_rows:
            epoch_id = str(epoch.get("epoch_id") or "").strip()
            start = _safe_int(
                dict(epoch.get("start_boundary") or {}).get("absolute_frame_index")
            )
            end = _safe_int(
                dict(epoch.get("end_boundary") or {}).get("absolute_frame_index")
            )
            if epoch_id and start is not None and epoch_id in epoch_values:
                ranges.append((epoch_id, int(start), end))
        ranges.sort(key=lambda row: row[1])

        def epoch_for_frame(frame_index: int) -> Optional[str]:
            matches = [
                epoch_id
                for epoch_id, start, end in ranges
                if frame_index >= start and (end is None or frame_index < end)
            ]
            return matches[0] if len(matches) == 1 else None

        nickname_support: Dict[tuple[str, int], Counter[str]] = {}
        nickname_display: Dict[tuple[str, int, str], Counter[str]] = {}
        occupied: Dict[str, set[int]] = {epoch_id: set() for epoch_id, _, _ in ranges}
        transitions: Dict[str, List[Dict[str, Any]]] = {
            epoch_id: [] for epoch_id, _, _ in ranges
        }
        seen_transitions: set[tuple[Any, ...]] = set()

        for epoch_id, _, _ in ranges:
            preferred = epoch_values[epoch_id]
            preferred["source_identity"] = str(
                preferred.get("source_identity") or ""
            )
            occupied[epoch_id].update(
                int(seat)
                for seat in preferred.get("occupied_seats") or []
                if _safe_int(seat) is not None
            )
            for raw_seat, raw_state in dict(
                preferred.get("seat_states") or {}
            ).items():
                seat = _safe_int(raw_seat)
                state = (
                    str(dict(raw_state or {}).get("seat_state") or "")
                    if isinstance(raw_state, dict)
                    else str(raw_state or "")
                )
                if seat is not None and state.upper() == "SITOUT":
                    occupied[epoch_id].add(int(seat))
            occupied[epoch_id].difference_update(
                int(seat)
                for seat in preferred.get("empty_seats") or []
                if _safe_int(seat) is not None
            )
            roster = self._authoritative_identity_roster(preferred)
            identity_by_seat = dict(preferred.get("identity_by_seat") or {})
            for seat, actor in roster.items():
                identity_by_seat.setdefault(
                    int(seat),
                    {
                        "seat": int(seat),
                        "actor": actor,
                        "status": "RESOLVED",
                        "confidence": 1.0,
                        "provenance": "AUTHORITATIVE_CURRENT_EPOCH_ROSTER",
                    },
                )
                occupied[epoch_id].add(int(seat))
            for raw_seat, raw_provenance in dict(
                preferred.get("provenance") or {}
            ).items():
                seat = _safe_int(raw_seat)
                effective = dict(dict(raw_provenance or {}).get("effective") or {})
                if seat is not None and effective.get("occupied") is not False and (
                    effective.get("occupied") is True
                    or str(effective.get("nickname") or "").strip()
                    or str(effective.get("seat_state") or "").upper() == "SITOUT"
                ):
                    occupied[epoch_id].add(int(seat))
            preferred["identity_by_seat"] = identity_by_seat

        for frame in frame_results:
            frame_index = int(frame.parser_meta.frame_index)
            epoch_id = epoch_for_frame(frame_index)
            if epoch_id is None:
                continue
            observations: Dict[int, set[str]] = {}
            for raw_seat, raw_actor in dict(frame.table_context.seat_map or {}).items():
                seat = _safe_int(raw_seat)
                actor = str(raw_actor or "").strip()
                if seat is not None and actor:
                    observations.setdefault(int(seat), set()).add(actor)
                    occupied[epoch_id].add(int(seat))
            for seat_info in frame.seats or []:
                seat = _safe_int(seat_info.seat_no)
                if seat is None:
                    continue
                actor = str(seat_info.nick or seat_info.nick_raw or "").strip()
                if actor:
                    observations.setdefault(int(seat), set()).add(actor)
                if (
                    actor
                    or str(seat_info.seat_state or "").upper() == "SITOUT"
                    or seat_info.seat_active
                    or seat_info.in_hand is not None
                ):
                    occupied[epoch_id].add(int(seat))
            for seat, actors in observations.items():
                for actor in actors:
                    key = self.chat_parser._normalize_nick_key(actor)
                    if not key:
                        continue
                    nickname_support.setdefault((epoch_id, seat), Counter())[key] += 1
                    nickname_display.setdefault((epoch_id, seat, key), Counter())[actor] += 1

            for event in frame.table_context.chat_events or []:
                event_type = str(event.get("event_type") or "").strip().lower()
                if event_type not in {
                    "player_left",
                    "player_joined",
                    "empty_seat",
                    "seat_became_empty",
                    "occupant_changed",
                }:
                    continue
                transition = {
                    "event_type": event_type,
                    "seat": _safe_int(event.get("seat") or event.get("actor_seat")),
                    "actor": str(event.get("actor") or event.get("nick_resolved") or "").strip() or None,
                    "source_frame_index": frame_index,
                }
                marker = (
                    epoch_id,
                    event_type,
                    transition["seat"],
                    transition["actor"],
                )
                if marker not in seen_transitions:
                    seen_transitions.add(marker)
                    transitions[epoch_id].append(transition)

        for epoch_id, _, _ in ranges:
            preferred = epoch_values[epoch_id]
            identity_by_seat = dict(preferred.get("identity_by_seat") or {})
            candidates: Dict[int, tuple[str, str, int, int]] = {}
            for (candidate_epoch, seat), counts in nickname_support.items():
                if candidate_epoch != epoch_id or seat in identity_by_seat or not counts:
                    continue
                total = sum(counts.values())
                key, support = counts.most_common(1)[0]
                if support < 2 or support / max(1, total) < 0.8:
                    continue
                display = nickname_display[(epoch_id, seat, key)].most_common(1)[0][0]
                candidates[seat] = (key, display, support, total)
            keys_by_seat = {seat: row[0] for seat, row in candidates.items()}
            for seat, (key, actor, support, total) in candidates.items():
                if sum(1 for value in keys_by_seat.values() if value == key) != 1:
                    continue
                identity_by_seat[seat] = {
                    "seat": seat,
                    "actor": actor,
                    "status": "RESOLVED",
                    "confidence": float(support / total),
                    "provenance": "DERIVED_SAME_HAND_STABLE_SEAT_OCCUPANT",
                    "support_frames": int(support),
                    "observed_frames": int(total),
                }
                report["same_hand_stable_identities"] += 1
                report["same_hand_candidate_rows"].append(
                    {
                        "epoch": epoch_id,
                        "seat": int(seat),
                        "actor": actor,
                        "confidence": float(support / total),
                        "provenance": "DERIVED_SAME_HAND_STABLE_SEAT_OCCUPANT",
                        "support_frames": int(support),
                        "observed_frames": int(total),
                    }
                )
            preferred["identity_by_seat"] = identity_by_seat
            preferred["occupied_seats"] = sorted(occupied[epoch_id])

        continuity = resolve_multi_hand_identity_continuity(
            epoch_order=[epoch_id for epoch_id, _, _ in ranges],
            epoch_production_values=epoch_values,
            transitions_by_epoch=transitions,
            max_gap_hands=4,
        )
        continuity_audit = dict(continuity.get("audit") or {})
        resolved_continuity_values = {
            str(epoch): deepcopy(dict(values or {}))
            for epoch, values in dict(continuity.get("epoch_values") or {}).items()
        }
        report.update(continuity_audit)
        candidate_rows = [
            deepcopy(dict(row))
            for row in continuity_audit.get("derived_rows") or []
            if isinstance(row, dict)
        ]
        blocked_rows = [
            dict(row)
            for row in continuity_audit.get("blocked_rows") or []
            if isinstance(row, dict)
        ]
        transition_reasons = {
            "player_left",
            "player_joined",
            "occupant_changed",
            "empty_seat",
            "seat_became_empty",
        }
        conflict_reasons = {
            "confident_different_nickname",
            "same_actor_proven_in_different_seat",
        }
        report["derived_identity_candidates_total"] = int(
            report.get("same_hand_stable_identities") or 0
        ) + len(candidate_rows)
        report["derived_identity_candidates_blocked_transition"] = sum(
            str(row.get("reason") or "") in transition_reasons
            for row in blocked_rows
        )
        report["derived_identity_candidates_blocked_conflict"] = sum(
            str(row.get("reason") or "") in conflict_reasons for row in blocked_rows
        )
        report["derived_identity_candidates_blocked_source_change"] = sum(
            str(row.get("reason") or "") == "source_identity_changed"
            for row in blocked_rows
        )

        production_values = deepcopy(supplied_epoch_values)
        for epoch_id, resolved_values in resolved_continuity_values.items():
            if not str(resolved_values.get("source_identity") or "").strip():
                continue
            target_values = production_values.setdefault(epoch_id, {})
            for field in (
                "source_identity",
                "occupied_seats",
                "occupant_by_seat",
                "occupant_continuity_contract",
            ):
                if field in resolved_values:
                    target_values[field] = deepcopy(resolved_values[field])
        applied_rows: List[Dict[str, Any]] = []
        shadow_rows: List[Dict[str, Any]] = [
            {**deepcopy(dict(row)), "application_status": "SHADOW_ONLY_SAME_HAND"}
            for row in report.get("same_hand_candidate_rows") or []
            if isinstance(row, dict)
        ]
        for candidate in candidate_rows:
            target_epoch = str(candidate.get("epoch") or "").strip()
            seat = _safe_int(candidate.get("seat"))
            actor = str(candidate.get("actor") or "").strip()
            actor_key = _identity_actor_key(actor)
            source_identity = str(
                candidate.get("source_identity") or "PokerDom:current-table"
            ).strip()
            source_epochs = [
                str(epoch) for epoch in candidate.get("source_epochs") or []
            ]
            endpoint_rows: List[Dict[str, Any]] = []
            for endpoint_epoch in source_epochs[:2]:
                anchor_provenance = list(
                    trusted_chain_anchors.get(
                        (
                            endpoint_epoch,
                            int(seat) if seat is not None else -1,
                            actor_key,
                            source_identity,
                        ),
                        [],
                    )
                )
                endpoint_rows.append(
                    {
                        "epoch": endpoint_epoch,
                        "seat": seat,
                        "actor": actor or None,
                        "source_identity": source_identity,
                        "trusted": bool(anchor_provenance),
                        "provenance": anchor_provenance,
                    }
                )
            trusted_endpoints = [row for row in endpoint_rows if row["trusted"]]
            anchor_provenance = list(
                dict.fromkeys(
                    provenance
                    for row in trusted_endpoints
                    for provenance in row["provenance"]
                )
            )
            anchor_epochs = [str(row["epoch"]) for row in trusted_endpoints]
            evidence_row = {
                **deepcopy(candidate),
                "anchor_left": endpoint_rows[0] if endpoint_rows else None,
                "anchor_right": endpoint_rows[1] if len(endpoint_rows) > 1 else None,
                "anchor_provenance": anchor_provenance,
                "anchor_epochs": anchor_epochs,
            }
            if (
                not target_epoch
                or seat is None
                or not actor_key
                or not trusted_endpoints
            ):
                evidence_row["application_status"] = "SHADOW_ONLY_NO_CHAIN_ANCHOR"
                shadow_rows.append(evidence_row)
                continue

            target_values = production_values.setdefault(target_epoch, {})
            existing_identities = deepcopy(
                dict(target_values.get("identity_by_seat") or {})
            )
            existing = existing_identities.get(int(seat))
            if existing is None:
                existing = existing_identities.get(str(int(seat)))
            existing_actor = (
                str(dict(existing).get("actor") or "").strip()
                if isinstance(existing, dict)
                else str(existing or "").strip()
            )
            if existing_actor and _identity_actor_key(existing_actor) != actor_key:
                evidence_row["application_status"] = "SHADOW_ONLY_CONFLICT"
                shadow_rows.append(evidence_row)
                report["derived_identity_candidates_blocked_conflict"] += 1
                continue

            identity = {
                key: deepcopy(value)
                for key, value in candidate.items()
                if key != "epoch"
            }
            identity["anchor_epochs"] = anchor_epochs
            identity["anchor_provenance"] = anchor_provenance
            existing_identities[int(seat)] = identity
            target_values["identity_by_seat"] = existing_identities
            target_values.setdefault("source_identity", source_identity)
            evidence_row["application_status"] = "APPLIED_CHAIN_SCOPED"
            applied_rows.append(evidence_row)

        report["derived_identity_candidates_applied"] = len(applied_rows)
        report["derived_identity_candidates_shadow_only"] = len(shadow_rows)
        report["derived_identity_candidates_blocked_no_chain_anchor"] = sum(
            str(row.get("application_status") or "")
            == "SHADOW_ONLY_NO_CHAIN_ANCHOR"
            for row in shadow_rows
        )
        report["shadow_identity_candidates_not_applied"] = len(shadow_rows)
        report["applied_identity_rows"] = applied_rows
        report["shadow_identity_rows"] = shadow_rows
        report["derived_rows"] = applied_rows
        report["identities_upgraded_backward_from_future_hand"] = len(applied_rows)
        report["unresolved_identities"] = sum(
            len(
                occupied[epoch_id]
                - set(
                    self._authoritative_identity_roster(
                        dict(production_values.get(epoch_id) or {})
                    )
                )
            )
            for epoch_id, _, _ in ranges
        )
        if applied_rows:
            report["status"] = "applied_chain_scoped"
            report["application_mode"] = "CHAIN_SCOPED_AUTHORITATIVE_ANCHORS"
        else:
            report["status"] = (
                "shadow_no_authoritative_snapshot_values"
                if not had_supplied_epoch_values
                else "shadow_no_chain_authority"
            )
            report["application_mode"] = "SHADOW_ONLY"
        self._identity_continuity_report = report
        return production_values

    def aggregate_frames(
        self,
        frame_results: List[FrameResult],
        *,
        authoritative_epochs: Optional[Iterable[Dict[str, Any]]] = None,
        hand_epoch_mode: HandEpochAuthorityMode | str = HandEpochAuthorityMode.OFF,
        epoch_production_values: Optional[Dict[str, Dict[str, Dict[int, Any]]]] = None,
        seat_timeline_candidates: Optional[Iterable[Dict[str, Any]]] = None,
        seat_timeline_mode: SeatTimelineMode | str = SeatTimelineMode.OFF,
        seat_timeline_source_fps: Optional[float] = None,
    ) -> HandRecord:
        if not frame_results:
            return HandRecord()

        aggregate_started = time.perf_counter()
        record = HandRecord()
        record.frame_refs = [fr.parser_meta.image_path for fr in frame_results if fr.parser_meta.image_path]

        parsed_epoch_mode = (
            hand_epoch_mode
            if isinstance(hand_epoch_mode, HandEpochAuthorityMode)
            else HandEpochAuthorityMode(str(hand_epoch_mode).strip().upper())
        )
        authoritative_epoch_rows = list(authoritative_epochs or [])
        epoch_production_values = self._resolve_epoch_identity_continuity(
            frame_results,
            authoritative_epochs=authoritative_epoch_rows,
            epoch_production_values=epoch_production_values,
        )

        self._identity_binding_report = self._bind_action_occurrences_to_epoch_identity(
            frame_results,
            authoritative_epochs=authoritative_epoch_rows,
            epoch_production_values=epoch_production_values,
        )

        merge_started = time.perf_counter()
        canonical_events = self._merge_canonical_events(
            frame_results,
            authoritative_epochs=authoritative_epoch_rows,
            hand_epoch_mode=parsed_epoch_mode,
        )
        canonical_events = self._assign_authoritative_epoch_membership(
            canonical_events,
            authoritative_epochs=authoritative_epoch_rows,
            hand_epoch_mode=parsed_epoch_mode,
        )
        merge_elapsed = time.perf_counter() - merge_started
        record.canonical_events = canonical_events
        record.chat_events = [self._to_chat_event_model(ev, idx) for idx, ev in enumerate(canonical_events)]
        record.hand_id = self._extract_hand_id(canonical_events)

        record.seat_map = self._build_seat_map(frame_results)
        record.starting_stacks = self._aggregate_stacks(
            frame_results,
            record.seat_map,
            canonical_events=canonical_events,
        )
        record.players = list(record.seat_map.values())

        table_anchor_started = time.perf_counter()
        table_anchor_stream = extract_table_anchor_stream(frame_results)
        table_anchor_elapsed = time.perf_counter() - table_anchor_started

        parsed_seat_timeline_mode = (
            seat_timeline_mode
            if isinstance(seat_timeline_mode, SeatTimelineMode)
            else SeatTimelineMode.from_value(seat_timeline_mode)
        )
        if parsed_seat_timeline_mode is SeatTimelineMode.OFF:
            scoped_seat_timeline = []
            seat_timeline_scope_report = {
                "schema_version": "seat-timeline-scope.v1",
                "mode": "off",
                "input_candidates": 0,
                "scoped_candidates": 0,
                "boundary_safe": 0,
                "actor_resolved": 0,
                "rejection_reasons": {},
                "authoritative_epochs": len(authoritative_epoch_rows),
            }
        else:
            scoped_seat_timeline, seat_timeline_scope_report = (
                scope_seat_timeline_candidates(
                    list(seat_timeline_candidates or []),
                    frame_results=frame_results,
                    authoritative_epochs=authoritative_epoch_rows,
                    epoch_production_values=epoch_production_values,
                )
            )
            seat_timeline_scope_report["mode"] = parsed_seat_timeline_mode.value

        hand_assembly_started = time.perf_counter()
        assembly_bundle = self.hand_assembler.assemble(
            canonical_events,
            seat_map=record.seat_map,
            starting_stacks=record.starting_stacks,
            room="PokerDom",
            table_anchor_stream=table_anchor_stream,
            epoch_production_values=epoch_production_values,
            hand_epoch_mode=parsed_epoch_mode,
            seat_timeline_candidates=scoped_seat_timeline,
            seat_timeline_mode=parsed_seat_timeline_mode,
            seat_timeline_source_fps=seat_timeline_source_fps,
        )
        hand_assembly_elapsed = time.perf_counter() - hand_assembly_started
        record.assembled_hands = list(assembly_bundle.get("hands") or [])
        # Keep the public hand-level stack view aligned with the authoritative
        # hand-start reconciliation.  In particular, an explicitly hidden
        # SITOUT stack must remove an older OCR/cache seed instead of leaking a
        # fake numeric value into the top-level record.
        for assembled in record.assembled_hands:
            for normalized in dict(
                (assembled.get("starting_stack_normalization") or {}).get("seats") or {}
            ).values():
                if (
                    str(normalized.get("seat_state") or "").upper() == "SITOUT"
                    and normalized.get("stack_visible") is False
                ):
                    player = str(normalized.get("nickname") or "").strip()
                    if player:
                        record.starting_stacks.pop(player, None)
        if epoch_production_values:
            canonical_events = self._apply_frozen_epoch_actors(
                canonical_events,
                record.assembled_hands,
                epoch_production_values=epoch_production_values,
            )
        canonical_events = self._apply_preflop_legality_decisions(
            canonical_events,
            record.assembled_hands,
        )
        record.canonical_events = canonical_events
        record.chat_events = [
            self._to_chat_event_model(ev, idx) for idx, ev in enumerate(canonical_events)
        ]
        record.hand_assembly_report = dict(assembly_bundle.get("report") or {})
        if parsed_seat_timeline_mode is not SeatTimelineMode.OFF:
            record.hand_assembly_report["seat_timeline_scope"] = dict(
                seat_timeline_scope_report
            )
        if self._identity_binding_report:
            record.hand_assembly_report["identity_binding"] = dict(
                self._identity_binding_report
            )
        if self._identity_continuity_report:
            record.hand_assembly_report["identity_continuity"] = dict(
                self._identity_continuity_report
            )
        if self._stack_aggregation_diagnostics:
            record.hand_assembly_report["starting_stack_aggregation"] = dict(
                self._stack_aggregation_diagnostics
            )
        if self._epoch_membership_report:
            record.hand_assembly_report["hand_epoch_membership"] = dict(
                self._epoch_membership_report
            )
        line_classification_report = self._aggregate_chat_line_classification(frame_results)
        if line_classification_report:
            record.hand_assembly_report["chat_line_classification"] = line_classification_report

        complete_hand_report = enrich_complete_hand_records(
            record.assembled_hands,
            frame_results,
            authoritative_epochs=authoritative_epoch_rows,
        )
        record.complete_hand_report = complete_hand_report
        record.hand_histories = [
            render_hand_history(hand) for hand in record.assembled_hands
        ]
        record.human_readable_hand_history = render_hand_histories(
            record.assembled_hands
        ) if record.assembled_hands else ""
        record.hand_assembly_report["complete_hand_enrichment"] = complete_hand_report

        runtime_timing = dict(record.hand_assembly_report.get("runtime_timing") or {})
        table_anchor_timing = dict(table_anchor_stream.get("timing") or {})
        table_anchor_runtime = {
            "timing": table_anchor_timing,
            "summary": dict(table_anchor_stream.get("summary") or {}),
            "config": dict(table_anchor_stream.get("config") or {}),
        }
        runtime_timing.update(
            {
                "aggregate_frames_total_sec": float(round(time.perf_counter() - aggregate_started, 6)),
                "merge_dedup_worker_sec": float(round(merge_elapsed, 6)),
                "table_anchor_extraction_sec": float(round(table_anchor_elapsed, 6)),
                "hand_assembly_total_sec": float(round(hand_assembly_elapsed, 6)),
                "table_anchor": table_anchor_runtime,
            }
        )
        record.hand_assembly_report["runtime_timing"] = runtime_timing

        if record.assembled_hands:
            first_hand = dict(record.assembled_hands[0])
            record.hand_timeline = first_hand
            if first_hand.get("hand_id"):
                record.hand_id = str(first_hand.get("hand_id"))
        else:
            record.hand_timeline = self._build_hand_timeline(record, canonical_events)

        record.actions = self.chat_parser.events_to_actions(canonical_events)
        record.board = self.chat_parser.extract_board_cards(canonical_events)
        record.board_from_chat = bool(record.board)
        record.showdown = self._extract_showdown(canonical_events)
        record.winners = self._extract_winners(canonical_events)
        record.confidence_summary = self._calculate_confidence(frame_results, record)
        return record

    def _bind_action_occurrences_to_epoch_identity(
        self,
        frame_results: List[FrameResult],
        *,
        authoritative_epochs: Optional[Iterable[Dict[str, Any]]],
        epoch_production_values: Optional[Dict[str, Dict[str, Dict[int, Any]]]],
    ) -> Dict[str, Any]:
        """Rebind raw action/ante occurrences after authoritative identity exists.

        Frame parsing necessarily precedes HandEpoch snapshot reconciliation.
        Therefore an action whose raw actor does not match a transient local
        roster may be absent from ``chat_events`` even though the source
        occurrence is retained by structured chat reconstruction.  This pass
        reparses that retained occurrence against the resolved current-epoch
        roster.  It never infers an actor from betting order.
        """

        epoch_values = dict(epoch_production_values or {})
        epochs = list(authoritative_epochs or [])
        report: Dict[str, Any] = {
            "schema_version": "identity-binding.v1",
            "attempted_action_occurrences": 0,
            "recovered_action_occurrences": 0,
            "attempted_ante_occurrences": 0,
            "recovered_ante_occurrences": 0,
            "upgraded_existing_occurrences": 0,
            "actor_identity_upgrades": 0,
            "seat_substitutions": 0,
            "cross_epoch_unsafe_bindings": 0,
            "occurrence_parse_errors": 0,
            "unresolved_action_occurrences": 0,
            "unresolved_ante_occurrences": 0,
            "rejection_reasons": {},
            "examples": [],
        }
        if not frame_results or not epochs or not epoch_values:
            report["status"] = "not_applicable_no_authoritative_identity"
            return report

        epoch_ranges: List[tuple[str, int, Optional[int]]] = []
        for epoch in epochs:
            epoch_id = str(epoch.get("epoch_id") or "").strip()
            start = _safe_int(dict(epoch.get("start_boundary") or {}).get("absolute_frame_index"))
            end = _safe_int(dict(epoch.get("end_boundary") or {}).get("absolute_frame_index"))
            if epoch_id and start is not None:
                epoch_ranges.append((epoch_id, int(start), end))

        def epoch_for_frame(frame_index: int) -> Optional[str]:
            matches = [
                epoch_id
                for epoch_id, start, end in epoch_ranges
                if int(frame_index) >= start and (end is None or int(frame_index) < end)
            ]
            return matches[0] if len(matches) == 1 else None

        for frame in frame_results:
            frame_index = int(frame.parser_meta.frame_index)
            epoch_id = epoch_for_frame(frame_index)
            preferred = dict(epoch_values.get(str(epoch_id)) or {}) if epoch_id else {}
            roster = self._authoritative_identity_roster(preferred)
            if not roster:
                continue
            aliases_by_seat: Dict[int, set[str]] = {
                int(seat): {str(player).strip()}
                for seat, player in roster.items()
            }
            for seat, raw_provenance in dict(preferred.get("provenance") or {}).items():
                seat_no = _safe_int(seat)
                if seat_no is None or seat_no not in roster:
                    continue
                detail = dict(raw_provenance or {})
                for section in ("local", "api", "effective"):
                    alias = str(dict(detail.get(section) or {}).get("nickname") or "").strip()
                    if alias:
                        aliases_by_seat.setdefault(seat_no, set()).add(alias)

            debug = dict(frame.parser_meta.chat_reconstruction_debug or {})
            messages = list(debug.get("new_messages") or frame.table_context.chat_reconstruction_new_lines or [])
            occurrence_ids = list(debug.get("new_message_occurrence_ids") or [])
            if not messages:
                continue

            existing = list(frame.table_context.chat_events or [])
            existing_by_occurrence = {
                str(event.get("action_occurrence_id") or event.get("occurrence_id") or ""): index
                for index, event in enumerate(existing)
                if isinstance(event, dict)
                and str(event.get("action_occurrence_id") or event.get("occurrence_id") or "")
            }
            for message_index, message in enumerate(messages):
                occurrence_id = (
                    str(occurrence_ids[message_index] or "")
                    if message_index < len(occurrence_ids)
                    else ""
                )
                occurrence_family = "action"
                try:
                    raw_rows = self.chat_parser.parse_action_occurrences(
                        [str(message)],
                        known_nicks_map={},
                        occurrence_ids=[occurrence_id],
                    )
                    if not raw_rows:
                        raw_rows = [
                            row
                            for row in self.chat_parser.parse_chip_occurrences(
                                [str(message)],
                                known_nicks_map={},
                                occurrence_ids=[occurrence_id],
                            )
                            if str(row.get("event_type") or "").strip().lower()
                            == "posts_ante"
                        ]
                        occurrence_family = "ante"
                except (IndexError, KeyError, TypeError, ValueError) as exc:
                    # Identity enrichment may not remove a retained physical
                    # occurrence or abort the hand.  Keep malformed late-
                    # reparse candidates unresolved and report them explicitly.
                    report["occurrence_parse_errors"] += 1
                    reasons = dict(report["rejection_reasons"])
                    reason = f"occurrence_reparse_error:{type(exc).__name__}"
                    reasons[reason] = int(reasons.get(reason) or 0) + 1
                    report["rejection_reasons"] = reasons
                    if len(report["examples"]) < 20:
                        report["examples"].append(
                            {
                                "source_frame_index": frame_index,
                                "epoch_id": epoch_id,
                                "raw_actor_text": None,
                                "resolved_actor_identity": None,
                                "resolved_actor_seat": None,
                                "identity_resolution_source": None,
                                "competing_candidates": sorted(roster.values()),
                                "rejection_reason": reason,
                                "occurrence_id": occurrence_id or None,
                            }
                        )
                    continue
                if not raw_rows:
                    continue
                attempted_key = f"attempted_{occurrence_family}_occurrences"
                report[attempted_key] += 1
                explicit_raw_actor = self.chat_parser._explicit_raw_actor_token(
                    str(message)
                )
                raw_actor = str(
                    explicit_raw_actor or raw_rows[0].get("nick_raw") or ""
                ).strip()
                raw_actor_key = self.chat_parser._normalize_nick_key(raw_actor)
                identity_seats = {
                    int(seat)
                    for seat, aliases in aliases_by_seat.items()
                    if raw_actor_key
                    and any(
                        self.chat_parser._normalize_nick_key(alias) == raw_actor_key
                        for alias in aliases
                    )
                }
                # Authoritative binding is deliberately exact after the
                # parser's OCR-visual normalization.  Generic fuzzy scoring is
                # insufficient identity proof, especially when two seated
                # players have similar names.
                rebound: List[Dict[str, Any]] = []
                if len(identity_seats) == 1:
                    resolved_seat = next(iter(identity_seats))
                    parsed = dict(raw_rows[0])
                    parsed.update({
                        "nick_raw": raw_actor,
                        "nick_resolved": roster[resolved_seat],
                        "actor_seat": int(resolved_seat),
                        "actor_seat_source": "AUTHORITATIVE_CURRENT_EPOCH_ROSTER",
                    })
                    rebound = [parsed]
                if not rebound:
                    reason = (
                        "competing_resolved_identity_candidates"
                        if len(identity_seats) > 1
                        else "raw_actor_not_in_resolved_epoch_identity_set"
                    )
                    unresolved_key = f"unresolved_{occurrence_family}_occurrences"
                    report[unresolved_key] += 1
                    reasons = dict(report["rejection_reasons"])
                    reasons[reason] = int(reasons.get(reason) or 0) + 1
                    report["rejection_reasons"] = reasons
                    if len(report["examples"]) < 20:
                        raw = dict(raw_rows[0])
                        report["examples"].append({
                            "source_frame_index": frame_index,
                            "epoch_id": epoch_id,
                            "raw_actor_text": raw.get("nick_raw"),
                            "resolved_actor_identity": None,
                            "resolved_actor_seat": None,
                            "identity_resolution_source": None,
                            "competing_candidates": sorted(roster.values()),
                            "rejection_reason": reason,
                            "occurrence_id": occurrence_id or None,
                        })
                    continue

                parsed = dict(rebound[0])
                actor = str(parsed.get("nick_resolved") or "").strip()
                actor_seat = _safe_int(parsed.get("actor_seat"))
                support_count = sum(1 for value in roster.values() if value == actor)
                parsed.update({
                    "_source_frame_index": frame_index,
                    "source_frame_index": frame_index,
                    "authoritative_epoch_id": epoch_id,
                    "raw_actor_text": parsed.get("nick_raw"),
                    "resolved_actor_identity": actor or None,
                    "resolved_actor_seat": actor_seat,
                    "identity_resolution_source": "AUTHORITATIVE_CURRENT_EPOCH_ROSTER",
                    "identity_support_count": int(support_count),
                    "identity_confidence": 1.0 if support_count == 1 else 0.0,
                    "identity_competing_candidates": [],
                    "identity_rejection_reason": None,
                })
                existing_index = existing_by_occurrence.get(occurrence_id) if occurrence_id else None
                if existing_index is None:
                    equivalent_indices = [
                        index
                        for index, event in enumerate(existing)
                        if isinstance(event, dict)
                        and str(event.get("raw_line") or "").strip()
                        == str(parsed.get("raw_line") or "").strip()
                        and str(event.get("event_type") or "").strip().lower()
                        == str(parsed.get("event_type") or "").strip().lower()
                        and _safe_int(event.get("amount"))
                        == _safe_int(parsed.get("amount"))
                    ]
                    if len(equivalent_indices) == 1:
                        # Legacy snapshot parsing and occurrence parsing may
                        # expose the same retained raw row through two paths.
                        # Upgrade that exact physical observation instead of
                        # appending a duplicate logical event.
                        existing_index = equivalent_indices[0]
                if existing_index is not None:
                    previous = dict(existing[existing_index])
                    previous_seat = _safe_int(
                        previous.get("actor_seat") or previous.get("seat")
                    )
                    if (
                        previous_seat is not None
                        and actor_seat is not None
                        and int(previous_seat) != int(actor_seat)
                    ):
                        report["seat_substitutions"] += 1
                        reasons = dict(report["rejection_reasons"])
                        reasons["conflicting_physical_seat"] = int(
                            reasons.get("conflicting_physical_seat") or 0
                        ) + 1
                        report["rejection_reasons"] = reasons
                        continue
                    physical_conflict = next(
                        (
                            key
                            for key in ("event_type", "amount", "street")
                            if previous.get(key) is not None
                            and parsed.get(key) is not None
                            and previous.get(key) != parsed.get(key)
                        ),
                        None,
                    )
                    if physical_conflict is not None:
                        reasons = dict(report["rejection_reasons"])
                        reason = f"conflicting_physical_{physical_conflict}"
                        reasons[reason] = int(reasons.get(reason) or 0) + 1
                        report["rejection_reasons"] = reasons
                        continue
                    previous_actor = str(
                        previous.get("actor")
                        or previous.get("nick_resolved")
                        or ""
                    ).strip()
                    previous.update(parsed)
                    existing[existing_index] = previous
                    report["upgraded_existing_occurrences"] += 1
                    if previous_actor != actor:
                        report["actor_identity_upgrades"] += 1
                else:
                    existing.append(parsed)
                    if occurrence_id:
                        existing_by_occurrence[occurrence_id] = len(existing) - 1
                    recovered_key = f"recovered_{occurrence_family}_occurrences"
                    report[recovered_key] += 1
                if len(report["examples"]) < 20:
                    report["examples"].append({
                        "source_frame_index": frame_index,
                        "epoch_id": epoch_id,
                        "raw_actor_text": parsed.get("nick_raw"),
                        "resolved_actor_identity": actor or None,
                        "resolved_actor_seat": actor_seat,
                        "identity_resolution_source": parsed["identity_resolution_source"],
                        "support_count": int(support_count),
                        "competing_candidates": [],
                        "rejection_reason": None,
                        "occurrence_id": occurrence_id or None,
                    })
            frame.table_context.chat_events = existing

        report["status"] = "applied"
        return report

    @staticmethod
    def _apply_frozen_epoch_actors(
        events: Iterable[Dict[str, Any]],
        hands: Iterable[Dict[str, Any]],
        *,
        epoch_production_values: Dict[str, Dict[str, Dict[int, Any]]],
    ) -> List[Dict[str, Any]]:
        """Project resolved hand seats back onto top-level canonical event actors."""
        resolved_by_index: Dict[int, tuple[int, str]] = {}
        event_sections = (
            "forced_bets", "preflop_events", "flop_events", "turn_events",
            "river_events", "showdown_events", "winner_events",
            "uncalled_bet_returned_events",
        )
        for hand in hands:
            epoch_id = str(hand.get("authoritative_epoch_id") or "")
            roster = HandAggregator._authoritative_identity_roster(
                dict(epoch_production_values.get(epoch_id) or {})
            )
            for section in event_sections:
                for event in hand.get(section) or []:
                    if event.get("inferred"):
                        continue
                    source_index = _safe_int(dict(event.get("source") or {}).get("event_index"))
                    seat = _safe_int(event.get("actor_seat"))
                    if source_index is None or seat is None or seat not in roster:
                        continue
                    resolved_by_index[int(source_index)] = (int(seat), roster[int(seat)])

        output: List[Dict[str, Any]] = []
        for index, raw in enumerate(events):
            row = dict(raw)
            resolved = resolved_by_index.get(int(index))
            if resolved is None:
                epoch_id = str(row.get("authoritative_epoch_id") or "")
                preferred = dict(epoch_production_values.get(epoch_id) or {})
                roster = HandAggregator._authoritative_identity_roster(preferred)
                observed = str(
                    row.get("nick_resolved") or row.get("actor") or row.get("nick_raw") or ""
                ).strip()
                matching_seats: set[int] = set()
                if observed:
                    for seat, provenance in dict(preferred.get("provenance") or {}).items():
                        detail = dict(provenance or {})
                        aliases = {
                            str(dict(detail.get(section) or {}).get("nickname") or "").strip()
                            for section in ("local", "api", "effective")
                        }
                        if observed in aliases and int(seat) in roster:
                            matching_seats.add(int(seat))
                if len(matching_seats) == 1:
                    seat = next(iter(matching_seats))
                    resolved = (seat, roster[seat])
            if resolved is not None:
                seat, actor = resolved
                existing_seat = _safe_int(row.get("actor_seat") or row.get("seat"))
                if existing_seat is not None and int(existing_seat) != int(seat):
                    output.append(row)
                    continue
                previous = str(row.get("nick_resolved") or "").strip() or None
                row["local_nick_resolved"] = previous
                row["nick_resolved"] = actor
                row["actor"] = actor
                row["actor_seat"] = seat
                row["effective_identity_source"] = "HAND_START_SNAPSHOT_FROZEN_ROSTER"
            output.append(row)
        return output

    @staticmethod
    def _apply_preflop_legality_decisions(
        events: Iterable[Dict[str, Any]],
        hands: Iterable[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Remove rejected observed actions from every canonical consumer."""
        accepted_by_index: Dict[int, Dict[str, Any]] = {}
        rejected_by_index: Dict[int, Dict[str, Any]] = {}
        for hand in hands:
            for event in hand.get("preflop_events") or []:
                if event.get("inferred"):
                    continue
                source_index = _safe_int(dict(event.get("source") or {}).get("event_index"))
                if source_index is not None:
                    accepted_by_index[int(source_index)] = dict(event)
            legality = dict(hand.get("preflop_legality") or {})
            for diagnostic in legality.get("diagnostics") or []:
                original = dict(diagnostic.get("original_event") or {})
                if original.get("inferred"):
                    continue
                source_index = _safe_int(dict(original.get("source") or {}).get("event_index"))
                if source_index is not None:
                    rejected_by_index[int(source_index)] = dict(diagnostic)

        output: List[Dict[str, Any]] = []
        for index, raw in enumerate(events):
            if int(index) in rejected_by_index and int(index) not in accepted_by_index:
                continue
            row = dict(raw)
            accepted = accepted_by_index.get(int(index))
            if accepted is not None:
                row["actor"] = accepted.get("actor")
                row["actor_seat"] = accepted.get("actor_seat")
                row["nick_resolved"] = accepted.get("actor") or row.get("nick_resolved")
                row["evidence_strength"] = accepted.get("evidence_strength")
                row["legality_status"] = accepted.get("legality_status")
                row["legality_reason"] = accepted.get("legality_reason")
            output.append(row)
        return output

    def _assign_authoritative_epoch_membership(
        self,
        events: Iterable[Dict[str, Any]],
        *,
        authoritative_epochs: Optional[Iterable[Dict[str, Any]]],
        hand_epoch_mode: HandEpochAuthorityMode | str = HandEpochAuthorityMode.OFF,
        update_report: bool = True,
    ) -> List[Dict[str, Any]]:
        """Attach exactly-one HandEpoch membership using fail-closed ranges."""

        rows = [dict(row) for row in events if isinstance(row, dict)]
        parsed_mode = (
            hand_epoch_mode
            if isinstance(hand_epoch_mode, HandEpochAuthorityMode)
            else HandEpochAuthorityMode(str(hand_epoch_mode).strip().upper())
        )
        epochs: List[Dict[str, Any]] = []
        for raw_epoch in list(authoritative_epochs or []):
            if not isinstance(raw_epoch, dict):
                continue
            epoch_id = str(raw_epoch.get("epoch_id") or "").strip()
            start_boundary = dict(raw_epoch.get("start_boundary") or {})
            end_boundary = dict(raw_epoch.get("end_boundary") or {})
            start_frame = _safe_int(
                start_boundary.get("absolute_frame_index", raw_epoch.get("start_absolute_source_frame"))
            )
            end_frame = _safe_int(
                end_boundary.get("absolute_frame_index", raw_epoch.get("end_absolute_source_frame"))
            )
            if not epoch_id or start_frame is None:
                continue
            epochs.append(
                {
                    "epoch_id": epoch_id,
                    "start_frame": int(start_frame),
                    "end_frame": None if end_frame is None else int(end_frame),
                    "source_identity": self._epoch_source_identity(raw_epoch),
                    "partial": bool(start_boundary.get("partial", raw_epoch.get("start_partial", False))),
                    "ordinal": _safe_int(raw_epoch.get("sequence_ordinal", raw_epoch.get("ordinal"))),
                }
            )
        epochs.sort(key=lambda row: (int(row["start_frame"]), int(row.get("ordinal") or 0)))
        duplicate_epoch_ids = len(epochs) - len(
            {str(row["epoch_id"]) for row in epochs}
        )
        range_conflicts = 0
        for index, epoch in enumerate(epochs):
            next_start = (
                int(epochs[index + 1]["start_frame"])
                if index + 1 < len(epochs)
                else None
            )
            explicit_end = _safe_int(epoch.get("end_frame"))
            if next_start is not None and next_start <= int(epoch["start_frame"]):
                range_conflicts += 1
            if (
                next_start is not None
                and explicit_end is not None
                and explicit_end > next_start
            ):
                range_conflicts += 1
            epoch["effective_end_frame"] = (
                min(explicit_end, next_start)
                if explicit_end is not None and next_start is not None
                else explicit_end
                if explicit_end is not None
                else next_start
            )

        report: Dict[str, Any] = {
            "schema_version": "hand-epoch-membership.v1",
            "mode": parsed_mode.value,
            "authority_provenance": (
                HandEpochAuthorityStatus.AUTHORITATIVE_HANDEPOCH.value
                if parsed_mode is HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH
                else HandEpochAuthorityStatus.LEGACY_DIAGNOSTIC.value
            ),
            "authoritative_epochs_total": len(epochs),
            "events_total": len(rows),
            "events_resolved": 0,
            "events_boundary_unresolved": 0,
            "conflicting_memberships": 0,
            "duplicate_epoch_ids": int(duplicate_epoch_ids),
            "epoch_range_conflicts": int(range_conflicts),
            "legacy_fallback_promoted_to_authority": 0,
        }

        for row in rows:
            source_frame = _safe_int(row.get("_source_frame_index"))
            matches = [
                epoch
                for epoch in epochs
                if source_frame is not None
                and int(source_frame) >= int(epoch["start_frame"])
                and (
                    epoch.get("effective_end_frame") is None
                    or int(source_frame) < int(epoch["effective_end_frame"])
                )
            ]
            structural_epoch_conflict = bool(
                parsed_mode is HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH
                and (duplicate_epoch_ids or range_conflicts)
            )
            if structural_epoch_conflict:
                matches = []
                report["conflicting_memberships"] += 1
            if len(matches) != 1:
                if len(matches) > 1:
                    report["conflicting_memberships"] += 1
                if parsed_mode is HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH:
                    for key in (
                        "authoritative_epoch_id",
                        "authoritative_epoch_start_frame",
                        "authoritative_epoch_end_frame",
                        "authoritative_epoch_partial",
                        "authoritative_epoch_ordinal",
                    ):
                        row.pop(key, None)
                    row["hand_epoch_authority_status"] = (
                        HandEpochAuthorityStatus.BOUNDARY_UNRESOLVED.value
                    )
                    row["hand_epoch_authority_reason"] = (
                        "conflicting_authoritative_epoch_ranges"
                        if structural_epoch_conflict
                        else
                        "conflicting_authoritative_epoch_membership"
                        if matches
                        else "event_outside_resolved_authoritative_epoch"
                    )
                    report["events_boundary_unresolved"] += 1
                continue
            membership = matches[0]
            row["authoritative_epoch_id"] = str(membership["epoch_id"])
            row["authoritative_epoch_start_frame"] = int(membership["start_frame"])
            row["authoritative_epoch_end_frame"] = membership.get(
                "effective_end_frame"
            )
            row["authoritative_epoch_partial"] = bool(membership.get("partial"))
            row["authoritative_epoch_ordinal"] = membership.get("ordinal")
            row["hand_epoch_authority_status"] = (
                HandEpochAuthorityStatus.AUTHORITATIVE_HANDEPOCH.value
            )
            row["hand_epoch_source_identity"] = membership.get("source_identity")
            report["events_resolved"] += 1
        if update_report:
            self._epoch_membership_report = report
        return rows

    @staticmethod
    def _epoch_source_identity(epoch: Dict[str, Any]) -> Optional[str]:
        table = dict(epoch.get("table_identity") or {})
        source_id = str(
            table.get("source_id")
            or dict(epoch.get("start_boundary") or {}).get("source_id")
            or ""
        ).strip()
        table_id = str(
            table.get("table_id")
            or dict(epoch.get("start_boundary") or {}).get("table_id")
            or ""
        ).strip()
        return f"{source_id}|{table_id}" if source_id and table_id else None

    def _aggregate_chat_line_classification(self, frame_results: Iterable[FrameResult]) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "lines_total": 0,
            "action_candidate_count": 0,
            "street_marker_candidate_count": 0,
            "winner_or_return_candidate_count": 0,
            "system_noise_count": 0,
            "player_chat_count": 0,
            "board_or_cards_candidate_count": 0,
            "unknown_noise_count": 0,
            "skipped_lines_count": 0,
            "snapshots_analyzed_count": 0,
            "filtered_lines_sample": [],
        }
        filtered_sample: List[Dict[str, Any]] = []

        for frame in frame_results:
            table_context = frame.table_context
            if bool(getattr(table_context, "chat_snapshot_reused", False)):
                continue

            stats = dict(getattr(table_context, "chat_line_class_stats", {}) or {})
            rows = list(getattr(table_context, "chat_line_classification", []) or [])
            if not stats and not rows:
                continue

            out["snapshots_analyzed_count"] = int(out.get("snapshots_analyzed_count", 0) or 0) + 1
            out["lines_total"] = int(out.get("lines_total", 0) or 0) + int(stats.get("lines_total", len(rows)) or len(rows))
            out["skipped_lines_count"] = int(out.get("skipped_lines_count", 0) or 0) + int(
                getattr(table_context, "chat_skipped_lines_count", 0) or stats.get("skipped_lines_count", 0) or 0
            )

            for line_class in LINE_CLASS_KEYS:
                metric_name = f"{line_class}_count"
                out[metric_name] = int(out.get(metric_name, 0) or 0) + int(stats.get(metric_name, 0) or 0)

            for row in rows:
                if not isinstance(row, dict):
                    continue
                if not bool(row.get("skipped_from_event_mapping")):
                    continue
                if len(filtered_sample) >= 80:
                    break
                filtered_sample.append(
                    {
                        "raw_line": str(row.get("raw_line") or ""),
                        "normalized_line": str(row.get("normalized_line") or ""),
                        "line_class": str(row.get("line_class") or ""),
                        "line_class_reason": str(row.get("line_class_reason") or ""),
                        "line_class_confidence": float(row.get("line_class_confidence") or 0.0),
                        "noise_subtype": row.get("noise_subtype"),
                        "skipped_from_event_mapping": bool(row.get("skipped_from_event_mapping")),
                    }
                )

        out["filtered_lines_sample"] = filtered_sample[:80]
        return out

    def _merge_canonical_events(
        self,
        frame_results: Iterable[FrameResult],
        *,
        authoritative_epochs: Optional[Iterable[Dict[str, Any]]] = None,
        hand_epoch_mode: HandEpochAuthorityMode | str = HandEpochAuthorityMode.OFF,
    ) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        last_seen_frame: Dict[tuple, int] = {}
        recent_semantic: List[Dict[str, Any]] = []
        last_action_frame_pos: Optional[int] = None
        last_result_frame_pos: Optional[int] = None
        emitted_chip_occurrences: set[tuple[str, str]] = set()
        epoch_rows = list(authoritative_epochs or [])
        active_epoch_key: Optional[str] = None
        epoch_initialized = False

        for frame_pos, frame in enumerate(frame_results):
            events = list(frame.table_context.chat_events or [])
            for event_pos, event in enumerate(events):
                if not isinstance(event, dict):
                    continue
                row = dict(event)
                row["_merge_frame_pos"] = int(frame_pos)
                row["_merge_event_pos"] = int(event_pos)
                recognition_frame = _safe_int(
                    getattr(frame.parser_meta, "frame_index", None)
                )
                occurrence_first_frame = _safe_int(
                    row.get("occurrence_first_source_frame_index")
                )
                row["_source_frame_index"] = (
                    occurrence_first_frame
                    if occurrence_first_frame is not None
                    else recognition_frame
                )
                if (
                    occurrence_first_frame is not None
                    and recognition_frame is not None
                    and int(occurrence_first_frame) != int(recognition_frame)
                ):
                    row["_recognition_source_frame_index"] = int(
                        recognition_frame
                    )
                if epoch_rows:
                    row = self._assign_authoritative_epoch_membership(
                        [row],
                        authoritative_epochs=epoch_rows,
                        hand_epoch_mode=hand_epoch_mode,
                        update_report=False,
                    )[0]
                hand_id = str(row.get("hand_id") or "").strip()
                epoch_key = str(row.get("authoritative_epoch_id") or "").strip()
                if not epoch_key:
                    if hand_id:
                        epoch_key = f"hand:{hand_id}"
                    elif str(active_epoch_key or "").startswith("hand:"):
                        epoch_key = str(active_epoch_key)
                    else:
                        epoch_key = "__unscoped__"
                if epoch_initialized and epoch_key != active_epoch_key:
                    # Deduplication is hand-scoped. In particular, an ante replay
                    # near the next boundary cannot suppress that next hand's
                    # independently observed ante row.
                    last_seen_frame.clear()
                    recent_semantic.clear()
                    emitted_chip_occurrences.clear()
                    last_action_frame_pos = None
                    last_result_frame_pos = None
                active_epoch_key = epoch_key
                epoch_initialized = True

                line_hash = str(row.get("line_hash") or "").strip()
                if not line_hash:
                    raw_line = str(row.get("raw_line") or row.get("raw_text") or "").strip()
                    evt_type = str(row.get("event_type") or "").strip()
                    line_hash = f"{evt_type}:{raw_line}"
                fingerprint = (
                    epoch_key,
                    str(row.get("hand_id") or ""),
                    str(row.get("event_type") or ""),
                    str(row.get("street") or ""),
                    line_hash,
                    str(row.get("nick_resolved") or row.get("nick_raw") or ""),
                    _event_get(row, "amount"),
                    _event_get(row, "line_index"),
                )
                prev_frame_pos = last_seen_frame.get(fingerprint)
                last_seen_frame[fingerprint] = int(frame_pos)
                # Suppress cache-reused duplicates from adjacent frames but keep
                # legitimate repeated lines when they reappear later in the stream.
                if prev_frame_pos is not None and (frame_pos - prev_frame_pos) <= 1:
                    continue
                occurrence_id = str(
                    row.get("chip_occurrence_id") or row.get("occurrence_id") or ""
                ).strip()
                if occurrence_id and _event_type(row) in {
                    *FORCED_BET_EVENT_TYPES,
                    *RESULT_EVENT_TYPES,
                }:
                    occurrence_key = (epoch_key, occurrence_id)
                    if occurrence_key in emitted_chip_occurrences:
                        continue
                    emitted_chip_occurrences.add(occurrence_key)
                if self._is_cross_street_bet_replay(
                    row=row,
                    later_frame_events=events[event_pos + 1 :],
                    recent_semantic=recent_semantic,
                ):
                    continue
                if self._should_temporally_collapse_semantic_duplicate(
                    row=row,
                    frame_pos=int(frame_pos),
                    recent_semantic=recent_semantic,
                    last_action_frame_pos=last_action_frame_pos,
                    last_result_frame_pos=last_result_frame_pos,
                ):
                    continue
                merged.append(row)
                self._track_semantic_event(
                    row=row,
                    frame_pos=int(frame_pos),
                    recent_semantic=recent_semantic,
                )

                et = _event_type(row)
                if et in ACTION_EVENT_TYPES:
                    last_action_frame_pos = int(frame_pos)
                if et in RESULT_EVENT_TYPES:
                    last_action_frame_pos = None
                    last_result_frame_pos = int(frame_pos)

        return self._trim_leading_showdown_prefix(merged)

    def _is_cross_street_bet_replay(
        self,
        *,
        row: Dict[str, Any],
        later_frame_events: Iterable[Dict[str, Any]],
        recent_semantic: List[Dict[str, Any]],
    ) -> bool:
        """Suppress an old-street bet only when stronger same-street evidence conflicts.

        Repeating the same bet size on consecutive streets remains legal. The
        replay classification requires both an earlier-street actor/amount
        match and a distinct all-in bet by that actor on the current street.
        """

        if _event_type(row) != "bets":
            return False
        actor_key = _normalize_semantic_actor(
            row.get("nick_resolved") or row.get("nick_raw") or row.get("actor") or ""
        )
        actor_raw_key = _normalize_semantic_actor(row.get("nick_raw") or "")
        amount = _safe_int(row.get("amount"))
        street = str(row.get("street") or "").strip().lower()
        if not actor_key or amount is None or not street:
            return False

        def tracked_actor_matches(prev: Dict[str, Any]) -> bool:
            previous_keys = {
                str(prev.get("actor_key") or ""),
                str(prev.get("actor_raw_key") or ""),
            }
            current_keys = {actor_key, actor_raw_key}
            return any(
                _actors_semantically_match(current, previous)
                for current in current_keys
                for previous in previous_keys
                if current and previous
            )

        prior_street_match = any(
            str(prev.get("event_type") or "") == "bets"
            and _safe_int(prev.get("amount")) == int(amount)
            and str(prev.get("street") or "").strip().lower() not in {"", street}
            and tracked_actor_matches(prev)
            for prev in recent_semantic
        )
        if not prior_street_match:
            return False

        def is_distinct_current_all_in(candidate: Dict[str, Any]) -> bool:
            if not isinstance(candidate, dict) or _event_type(candidate) != "bets":
                return False
            candidate_actor = _normalize_semantic_actor(
                candidate.get("nick_resolved")
                or candidate.get("nick_raw")
                or candidate.get("actor")
                or ""
            )
            candidate_amount = _safe_int(candidate.get("amount"))
            candidate_street = str(candidate.get("street") or "").strip().lower()
            return bool(
                candidate_actor
                and _actors_semantically_match(actor_key, candidate_actor)
                and candidate_amount is not None
                and int(candidate_amount) != int(amount)
                and candidate_street == street
                and str(candidate.get("status_flag") or "").strip().lower() == "all_in"
            )

        if any(is_distinct_current_all_in(candidate) for candidate in later_frame_events):
            return True
        return any(
            str(prev.get("event_type") or "") == "bets"
            and str(prev.get("street") or "").strip().lower() == street
            and str(prev.get("status_flag") or "").strip().lower() == "all_in"
            and _safe_int(prev.get("amount")) != int(amount)
            and tracked_actor_matches(prev)
            for prev in recent_semantic
        )

    def _semantic_window_for_event(self, event_type: str) -> int:
        et = str(event_type or "").strip().lower()
        if et in {"posts_ante", "posts_small_blind", "posts_big_blind"}:
            return 20
        if et == "raises_to":
            return 10
        if et in {"folds", "uncalled_bet_returned", "collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}:
            return 8
        return 2

    def _should_temporally_collapse_semantic_duplicate(
        self,
        *,
        row: Dict[str, Any],
        frame_pos: int,
        recent_semantic: List[Dict[str, Any]],
        last_action_frame_pos: Optional[int],
        last_result_frame_pos: Optional[int],
    ) -> bool:
        et = _event_type(row)
        if et not in SEMANTIC_COLLAPSE_EVENT_TYPES:
            return False

        actor_key = _normalize_semantic_actor(
            row.get("nick_resolved") or row.get("nick_raw") or row.get("actor") or ""
        )
        actor_raw_key = _normalize_semantic_actor(row.get("nick_raw") or "")
        amount = _safe_int(row.get("amount"))
        street = str(row.get("street") or "").strip().lower()
        pot_type = str(row.get("pot_type") or "").strip().lower()
        pattern_name = str(row.get("pattern_name") or "").strip().lower()
        text = _normalized_event_text(row)
        occurrence_id = str(
            row.get("action_occurrence_id")
            or row.get("chip_occurrence_id")
            or row.get("occurrence_id")
            or ""
        ).strip()

        if et == "raises_to" and pattern_name.endswith("_no_nick") and amount is not None:
            for prev in reversed(recent_semantic):
                delta = int(frame_pos - int(prev.get("frame_pos", frame_pos)))
                if delta > 12:
                    break
                if str(prev.get("event_type") or "") == "raises_to" and _safe_int(prev.get("amount")) == int(amount):
                    return True

        if (
            et in FORCED_BET_EVENT_TYPES
            and pattern_name.endswith("_no_nick")
            and last_action_frame_pos is not None
            and (int(frame_pos) - int(last_action_frame_pos)) <= 12
        ):
            for prev in reversed(recent_semantic):
                delta = int(frame_pos - int(prev.get("frame_pos", frame_pos)))
                if delta > 20:
                    break
                if str(prev.get("event_type") or "") == et:
                    return True

        if (
            et == "posts_ante"
            and pattern_name.endswith("_no_nick")
            and last_result_frame_pos is not None
            and (int(frame_pos) - int(last_result_frame_pos)) <= 2
        ):
            for prev in reversed(recent_semantic):
                delta = int(frame_pos - int(prev.get("frame_pos", frame_pos)))
                if delta > 20:
                    break
                if str(prev.get("event_type") or "") == "posts_ante":
                    return True

        if (
            et in {"posts_small_blind", "posts_big_blind"}
            and last_result_frame_pos is not None
            and (int(frame_pos) - int(last_result_frame_pos)) <= 2
        ):
            # Post-result blind tails frequently replay stale opening lines with
            # shifted actor OCR; collapse by event+amount unless a fresh ante block
            # has already started after result.
            has_ante_after_result = any(
                str(prev.get("event_type") or "") == "posts_ante"
                and int(prev.get("frame_pos", frame_pos)) > int(last_result_frame_pos)
                for prev in recent_semantic
            )
            if not has_ante_after_result:
                for prev in reversed(recent_semantic):
                    delta = int(frame_pos - int(prev.get("frame_pos", frame_pos)))
                    if delta > 24:
                        break
                    if str(prev.get("event_type") or "") != et:
                        continue
                    prev_amount = _safe_int(prev.get("amount"))
                    if amount is not None and prev_amount is not None and int(amount) != int(prev_amount):
                        continue
                    return True

        window = self._semantic_window_for_event(et)
        for prev in reversed(recent_semantic):
            prev_frame = int(prev.get("frame_pos", frame_pos))
            delta = int(frame_pos - prev_frame)
            if delta > window:
                break

            prev_type = str(prev.get("event_type") or "")
            if prev_type != et:
                continue

            prev_street = str(prev.get("street") or "").strip().lower()
            if street and prev_street and street != prev_street:
                continue

            prev_pot_type = str(prev.get("pot_type") or "").strip().lower()
            if pot_type and prev_pot_type and pot_type != prev_pot_type:
                continue

            prev_actor = str(prev.get("actor_key") or "")
            prev_actor_raw = str(prev.get("actor_raw_key") or "")
            prev_amount = _safe_int(prev.get("amount"))
            prev_text = str(prev.get("text") or "")
            previous_occurrence_id = str(prev.get("occurrence_id") or "").strip()

            if (
                occurrence_id
                and previous_occurrence_id
                and occurrence_id != previous_occurrence_id
            ):
                continue

            if et == "posts_ante":
                same_actor_key = bool(actor_key and prev_actor and actor_key == prev_actor)
                same_raw_actor_key = bool(actor_raw_key and prev_actor_raw and actor_raw_key == prev_actor_raw)
                if same_actor_key or same_raw_actor_key:
                    if amount is not None and prev_amount is not None and int(amount) != int(prev_amount):
                        if (
                            last_action_frame_pos is not None
                            and (int(frame_pos) - int(last_action_frame_pos)) <= 12
                        ):
                            return True
                        if (
                            last_result_frame_pos is not None
                            and (int(frame_pos) - int(last_result_frame_pos)) <= 2
                        ):
                            return True
                        if delta <= 1 and SequenceMatcher(a=text, b=prev_text).ratio() >= 0.94:
                            return True
                        continue
                    return True
                if (
                    (not actor_key or not prev_actor)
                    and amount is not None
                    and prev_amount is not None
                    and int(amount) == int(prev_amount)
                    and delta <= 1
                    and SequenceMatcher(a=text, b=prev_text).ratio() >= 0.90
                ):
                    return True
                continue

            if et in {"posts_small_blind", "posts_big_blind"}:
                if actor_key and prev_actor and actor_key == prev_actor:
                    return True
                if (
                    amount is not None
                    and prev_amount is not None
                    and int(amount) == int(prev_amount)
                    and delta <= 1
                    and SequenceMatcher(a=text, b=prev_text).ratio() >= 0.90
                ):
                    return True
                continue

            if amount is not None or prev_amount is not None:
                if amount != prev_amount:
                    continue

            if actor_key and prev_actor and _actors_semantically_match(actor_key, prev_actor):
                return True

            if (not actor_key or not prev_actor) and delta <= 1:
                if SequenceMatcher(a=text, b=prev_text).ratio() >= 0.90:
                    return True

        return False

    def _track_semantic_event(
        self,
        *,
        row: Dict[str, Any],
        frame_pos: int,
        recent_semantic: List[Dict[str, Any]],
    ) -> None:
        et = _event_type(row)
        if et not in SEMANTIC_COLLAPSE_EVENT_TYPES:
            return
        recent_semantic.append(
            {
                "event_type": et,
                "frame_pos": int(frame_pos),
                "actor_key": _normalize_semantic_actor(
                    row.get("nick_resolved") or row.get("nick_raw") or row.get("actor") or ""
                ),
                "actor_raw_key": _normalize_semantic_actor(row.get("nick_raw") or ""),
                "amount": _safe_int(row.get("amount")),
                "street": str(row.get("street") or "").strip().lower(),
                "pot_type": str(row.get("pot_type") or "").strip().lower(),
                "status_flag": str(row.get("status_flag") or "").strip().lower(),
                "occurrence_id": str(
                    row.get("action_occurrence_id")
                    or row.get("chip_occurrence_id")
                    or row.get("occurrence_id")
                    or ""
                ).strip(),
                "text": _normalized_event_text(row),
            }
        )
        retention = 30
        recent_semantic[:] = [
            item
            for item in recent_semantic
            if int(frame_pos - int(item.get("frame_pos", frame_pos))) <= retention
        ]

    def _trim_leading_showdown_prefix(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not events:
            return []
        idx = 0
        while idx < len(events) and _event_type(events[idx]) in SHOWDOWN_PREFIX_EVENT_TYPES:
            idx += 1
        if idx <= 0 or idx >= len(events):
            return events
        next_type = _event_type(events[idx])
        if next_type in HAND_OPENING_EVENT_TYPES:
            return list(events[idx:])
        return events

    def _extract_hand_id(self, events: Iterable[Dict[str, Any]]) -> Optional[str]:
        for ev in events:
            et = str(ev.get("event_type") or "").strip().lower()
            if et in {"hand_start", "new_hand"} and ev.get("hand_id"):
                return str(ev.get("hand_id"))
        return None

    def _build_seat_map(self, frame_results: Iterable[FrameResult]) -> Dict[int, str]:
        seat_votes: Dict[int, Counter[str]] = {}
        for frame in frame_results:
            for seat in frame.seats:
                if seat.seat_active and seat.nick:
                    slot = seat_votes.setdefault(int(seat.seat_no), Counter())
                    slot[str(seat.nick)] += 1
        out: Dict[int, str] = {}
        for seat_no, votes in seat_votes.items():
            if votes:
                out[int(seat_no)] = votes.most_common(1)[0][0]
        return out

    def _aggregate_stacks(
        self,
        frame_results: Iterable[FrameResult],
        seat_map: Dict[int, str],
        *,
        canonical_events: Optional[Iterable[Dict[str, Any]]] = None,
    ) -> Dict[str, int]:
        canonical_rows = list(canonical_events or [])
        self._stack_aggregation_diagnostics = {
            "schema_version": "starting-stack-aggregation.v1",
            "accepted": {},
            "quarantined": {},
        }
        stack_votes: Dict[str, Counter[int]] = {}
        observation_frames: Dict[str, Dict[int, List[int]]] = {}
        for frame in frame_results:
            source_frame = _safe_int(getattr(frame.parser_meta, "frame_index", None))
            for seat in frame.seats:
                if not seat.seat_active:
                    continue
                player = seat_map.get(int(seat.seat_no))
                if not player:
                    continue
                value = seat.stack_chips
                if value is None and seat.stack_bb is not None:
                    value = int(float(seat.stack_bb) * 1000)
                if value is None or value <= 0:
                    continue
                bucket = stack_votes.setdefault(player, Counter())
                bucket[int(value)] += 1
                if source_frame is not None:
                    observation_frames.setdefault(player, {}).setdefault(int(value), []).append(
                        int(source_frame)
                    )
        opening_epoch: Optional[Tuple[str, int, Optional[int]]] = None
        opening_forced = sorted(
            [
                event
                for event in canonical_rows
                if _event_type(event) in FORCED_BET_EVENT_TYPES
                and str(event.get("authoritative_epoch_id") or "").strip()
                and _safe_int(event.get("authoritative_epoch_start_frame")) is not None
                and not bool(event.get("authoritative_epoch_partial"))
            ],
            key=lambda event: int(
                _safe_int(event.get("authoritative_epoch_start_frame")) or 0
            ),
        )
        if opening_forced:
            first_forced = opening_forced[0]
            opening_id = str(first_forced.get("authoritative_epoch_id") or "")
            opening_start = int(
                _safe_int(first_forced.get("authoritative_epoch_start_frame")) or 0
            )
            opening_end = _safe_int(first_forced.get("authoritative_epoch_end_frame"))
            opening_epoch = (opening_id, opening_start, opening_end)
        out: Dict[str, int] = {}
        for player, votes in stack_votes.items():
            if votes:
                selected = int(votes.most_common(1)[0][0])
                if opening_epoch is not None:
                    opening_id, opening_start, opening_end = opening_epoch
                    first_table_chip_change = min(
                        [
                            int(source_frame)
                            for event in canonical_rows
                            if str(event.get("authoritative_epoch_id") or "")
                            == opening_id
                            and _event_type(event)
                            in PLAYER_CHIP_CHANGE_EVENT_TYPES
                            and (
                                source_frame := _safe_int(
                                    event.get("_source_frame_index")
                                )
                            )
                            is not None
                        ]
                        or [10**18]
                    )
                    player_chip_change = min(
                        [
                            int(source_frame)
                            for event in canonical_rows
                            if str(event.get("authoritative_epoch_id") or "")
                            == opening_id
                            and _event_type(event)
                            in PLAYER_CHIP_CHANGE_EVENT_TYPES
                            and _actors_semantically_match(
                                _normalize_semantic_actor(
                                    event.get("nick_resolved")
                                    or event.get("nick_raw")
                                    or ""
                                ),
                                _normalize_semantic_actor(player),
                            )
                            and (
                                source_frame := _safe_int(
                                    event.get("_source_frame_index")
                                )
                            )
                            is not None
                        ]
                        or [10**18]
                    )
                    opening_votes: Counter[int] = Counter()
                    for value, frames in observation_frames.get(player, {}).items():
                        # Once any voluntary action has occurred, a brand-new
                        # stack value is no longer safe as an opening seed.  A
                        # value already visible at that boundary may continue
                        # accumulating stability votes until this player's own
                        # chips change.  This admits same-frame OCR correction
                        # without mistaking later action state for an opening.
                        first_value_frame = min(frames or [10**18])
                        if int(first_value_frame) > int(first_table_chip_change):
                            continue
                        opening_votes[int(value)] += sum(
                            1
                            for source_frame in frames
                            if int(source_frame) >= int(opening_start)
                            and int(source_frame) < int(player_chip_change)
                            and (
                                opening_end is None
                                or int(source_frame) < int(opening_end)
                            )
                        )
                    opening_votes = Counter(
                        {value: count for value, count in opening_votes.items() if count > 0}
                    )
                    if not opening_votes:
                        # A value first seen after the opening hand's action
                        # boundary is evidence for that later state/hand, not a
                        # hand-start measurement.  Falling back to the global
                        # video mode here leaks settlement or later-hand stacks
                        # backwards into the initial carry lineage.
                        self._stack_aggregation_diagnostics["quarantined"][player] = {
                            "candidate_value": int(selected),
                            "candidate_observation_frames": list(
                                observation_frames.get(player, {}).get(selected, [])
                            ),
                            "opening_epoch_id": opening_id,
                            "opening_epoch_start_frame": int(opening_start),
                            "opening_epoch_end_frame": opening_end,
                            "first_table_chip_change_frame": (
                                None
                                if first_table_chip_change == 10**18
                                else int(first_table_chip_change)
                            ),
                            "reason": "no_candidate_observation_in_opening_hand_start_window",
                            "authoritative": False,
                        }
                        continue
                    selected = int(opening_votes.most_common(1)[0][0])
                first_observation = min(
                    observation_frames.get(player, {}).get(selected, []) or [0]
                )
                observed_opening_forced = self._observed_opening_forced_before_stack(
                    player=player,
                    observation_frame=int(first_observation),
                    canonical_events=canonical_rows,
                )
                out[player] = int(selected + observed_opening_forced)
                self._stack_aggregation_diagnostics["accepted"][player] = {
                    "observed_value": int(selected),
                    "math_seed": int(selected + observed_opening_forced),
                    "observation_frames": list(
                        observation_frames.get(player, {}).get(selected, [])
                    ),
                    "forced_bets_backed_up": int(observed_opening_forced),
                    "authoritative": True,
                }
        return out

    def _observed_opening_forced_before_stack(
        self,
        *,
        player: str,
        observation_frame: int,
        canonical_events: List[Dict[str, Any]],
    ) -> int:
        """Undo only directly observed forced bets already reflected in a stack.

        Player panels show action labels while antes/blinds are posted, so the
        first numeric stack can be a post-forced value. The adjustment is
        allowed only inside an authoritative epoch and before its first
        voluntary action; it never completes missing antes from the seat map.
        """

        if int(observation_frame) <= 0:
            return 0
        containing_epoch: Optional[str] = None
        for event in canonical_events:
            epoch_id = str(event.get("authoritative_epoch_id") or "").strip()
            start = _safe_int(event.get("authoritative_epoch_start_frame"))
            end = _safe_int(event.get("authoritative_epoch_end_frame"))
            if not epoch_id or start is None:
                continue
            if int(observation_frame) >= int(start) and (
                end is None or int(observation_frame) < int(end)
            ):
                containing_epoch = epoch_id
                break
        if not containing_epoch:
            return 0

        epoch_events = [
            event
            for event in canonical_events
            if str(event.get("authoritative_epoch_id") or "").strip()
            == containing_epoch
        ]
        first_player_chip_change_frame = min(
            [
                int(source_frame)
                for event in epoch_events
                if _event_type(event) in PLAYER_CHIP_CHANGE_EVENT_TYPES
                and _actors_semantically_match(
                    _normalize_semantic_actor(
                        event.get("nick_resolved")
                        or event.get("nick_raw")
                        or ""
                    ),
                    _normalize_semantic_actor(player),
                )
                and (source_frame := _safe_int(event.get("_source_frame_index")))
                is not None
            ]
            or [10**18]
        )
        if int(observation_frame) >= int(first_player_chip_change_frame):
            return 0

        total = 0
        for event in epoch_events:
            if _event_type(event) not in FORCED_BET_EVENT_TYPES:
                continue
            source_frame = _safe_int(event.get("_source_frame_index"))
            amount = _safe_int(event.get("amount"))
            actor_candidates = {
                _normalize_semantic_actor(event.get("nick_resolved") or ""),
                _normalize_semantic_actor(event.get("nick_raw") or ""),
            }
            player_key = _normalize_semantic_actor(player)
            if (
                source_frame is None
                or int(source_frame) >= int(observation_frame)
                or amount is None
                or int(amount) <= 0
                or not any(
                    _actors_semantically_match(actor, player_key)
                    for actor in actor_candidates
                    if actor
                )
            ):
                continue
            total += int(amount)
        return int(total)

    def _extract_showdown(self, events: Iterable[Dict[str, Any]]) -> List[ShowdownInfo]:
        out: List[ShowdownInfo] = []
        for ev in events:
            et = str(ev.get("event_type") or "").strip().lower()
            if et not in {"shows", "shows_hand", "doesnt_show_hand"}:
                continue
            player = str(ev.get("nick_resolved") or ev.get("nick_raw") or "").strip()
            if not player:
                continue
            out.append(
                ShowdownInfo(
                    player=player,
                    shown_cards=list(ev.get("cards") or []),
                    combination_text=str(ev.get("hand_name") or "") or None,
                    confidence=float(ev.get("parse_confidence") or 0.0),
                )
            )
        return out

    def _extract_winners(self, events: Iterable[Dict[str, Any]]) -> List[WinnerInfo]:
        out: List[WinnerInfo] = []
        for ev in events:
            et = str(ev.get("event_type") or "").strip().lower()
            if et not in {"collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}:
                continue
            player = str(ev.get("nick_resolved") or ev.get("nick_raw") or "").strip()
            if not player:
                continue
            amount = int(ev.get("amount") or 0)
            pot_type = str(ev.get("pot_type") or ("side" if "side" in et else "main"))
            out.append(WinnerInfo(player=player, amount=amount, bank_type=pot_type, raw_text=str(ev.get("raw_line") or "")))
        return out

    def _build_hand_timeline(self, record: HandRecord, events: List[Dict[str, Any]]) -> Dict[str, Any]:
        timeline: Dict[str, Any] = {
            "hand_id": record.hand_id,
            "table_snapshot": {
                "known_players": list(record.players),
                "seat_map": dict(record.seat_map),
            },
            "starting_stacks": dict(record.starting_stacks),
            "blind_level": {"small_blind": None, "big_blind": None, "ante": None, "level": None},
            "seat_state_changes": [],
            "preflop_events": [],
            "flop_marker": None,
            "flop_events": [],
            "turn_marker": None,
            "turn_events": [],
            "river_marker": None,
            "river_events": [],
            "showdown_events": [],
            "winner_events": [],
            "uncalled_bet_returned_events": [],
        }

        for ev in events:
            event_type = str(ev.get("event_type") or "").strip().lower()
            street = str(ev.get("street") or "").strip().lower()
            amount = ev.get("amount")
            if event_type == "posts_small_blind" and amount is not None:
                timeline["blind_level"]["small_blind"] = int(amount)
            elif event_type == "posts_big_blind" and amount is not None:
                timeline["blind_level"]["big_blind"] = int(amount)
            elif event_type == "posts_ante" and amount is not None:
                timeline["blind_level"]["ante"] = int(amount)
            elif event_type in {"ante_set"} and ev.get("ante") is not None:
                timeline["blind_level"]["ante"] = int(ev.get("ante"))
            elif event_type in {"blinds_set"}:
                if ev.get("blind_small") is not None:
                    timeline["blind_level"]["small_blind"] = int(ev.get("blind_small"))
                if ev.get("blind_big") is not None:
                    timeline["blind_level"]["big_blind"] = int(ev.get("blind_big"))
            elif event_type == "blind_level_up":
                timeline["blind_level"]["level"] = "up"

            if event_type in {"player_joined", "player_left", "player_sit_out", "player_back_in", "player_time_bank"}:
                timeline["seat_state_changes"].append(dict(ev))

            if event_type == "street_flop":
                timeline["flop_marker"] = dict(ev)
            elif event_type == "street_turn":
                timeline["turn_marker"] = dict(ev)
            elif event_type == "street_river":
                timeline["river_marker"] = dict(ev)

            if street == "preflop":
                timeline["preflop_events"].append(dict(ev))
            elif street == "flop":
                timeline["flop_events"].append(dict(ev))
            elif street == "turn":
                timeline["turn_events"].append(dict(ev))
            elif street == "river":
                timeline["river_events"].append(dict(ev))
            elif street == "showdown":
                timeline["showdown_events"].append(dict(ev))

            if event_type in {"collected_main_pot", "collected_side_pot", "collected_main_pot_with_hand"}:
                timeline["winner_events"].append(dict(ev))
            if event_type == "uncalled_bet_returned":
                timeline["uncalled_bet_returned_events"].append(dict(ev))

        return timeline

    def _calculate_confidence(self, frame_results: List[FrameResult], record: HandRecord) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if record.canonical_events:
            conf_vals = [float(ev.get("parse_confidence") or 0.0) for ev in record.canonical_events]
            out["chat_parsing"] = round(sum(conf_vals) / max(1, len(conf_vals)), 3)
        else:
            out["chat_parsing"] = 0.0
        out["seat_mapping"] = round(min(1.0, len(record.seat_map) / 6.0), 3) if record.seat_map else 0.0
        out["stack_values"] = round(min(1.0, len(record.starting_stacks) / 6.0), 3) if record.starting_stacks else 0.0
        out["actions"] = round(min(1.0, len(record.actions) / 12.0), 3) if record.actions else 0.0
        out["overall"] = round(sum(out.values()) / max(1, len(out)), 3)
        return out

    def _to_chat_event_model(self, event: Dict[str, Any], idx: int) -> ChatEvent:
        return ChatEvent(
            event_type=str(event.get("event_type") or ""),
            pattern_name=str(event.get("pattern_name") or ""),
            raw_text=str(event.get("raw_line") or ""),
            normalized_text=str(event.get("normalized_line") or ""),
            player_name=str(event.get("nick_resolved") or event.get("nick_raw") or "") or None,
            nick_raw=event.get("nick_raw"),
            nick_resolved=event.get("nick_resolved"),
            amount=int(event.get("amount") or 0) if event.get("amount") is not None else None,
            cards=list(event.get("cards") or []),
            street=None,
            hand_id=str(event.get("hand_id") or "") or None,
            hand_name=str(event.get("hand_name") or "") or None,
            blind_small=int(event.get("blind_small")) if event.get("blind_small") is not None else None,
            blind_big=int(event.get("blind_big")) if event.get("blind_big") is not None else None,
            ante=int(event.get("ante")) if event.get("ante") is not None else None,
            pot_type=str(event.get("pot_type") or "") or None,
            status_flag=str(event.get("status_flag") or "") or None,
            combination_text=str(event.get("hand_name") or "") or None,
            confidence=float(event.get("parse_confidence") or 0.0),
            canonical_action=str(event.get("canonical_action") or "") or None,
            unmatched_reason=str(event.get("unmatched_reason") or "") or None,
            line_index=int(event.get("line_index", idx) or idx),
        )

    def get_stack_snapshots(self, frame_results: List[FrameResult]) -> List[StackSnapshot]:
        snapshots: List[StackSnapshot] = []
        for frame in frame_results:
            frame_ref = frame.parser_meta.image_path or ""
            for seat in frame.seats:
                if seat.nick and seat.seat_active:
                    snapshots.append(
                        StackSnapshot(
                            player_name=seat.nick,
                            stack_chips=seat.stack_chips,
                            stack_raw=seat.stack_chips_raw or seat.stack_bb_raw,
                            seat_no=seat.seat_no,
                            frame_ref=frame_ref,
                            confidence=seat.confidence_score,
                        )
                    )
        return snapshots


def aggregate_frame_results(frame_results: List[FrameResult]) -> HandRecord:
    aggregator = HandAggregator()
    return aggregator.aggregate_frames(frame_results)

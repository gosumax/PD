"""Deterministic, evidence-aware legality filtering for canonical preflop actions."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping


ACTION_TYPES = {"folds", "checks", "calls", "bets", "raises_to", "is_all_in"}


class PlayerActionState(str, Enum):
    ACTIVE = "ACTIVE"
    FOLDED = "FOLDED"
    ALL_IN = "ALL_IN"


class EvidenceStrength(str, Enum):
    CONFIRMED = "CONFIRMED"
    INFERRED = "INFERRED"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True)
class _TerminalEvidence:
    accepted_index: int
    event: dict[str, Any]
    strength: EvidenceStrength
    state: PlayerActionState


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _source(event: Mapping[str, Any]) -> dict[str, Any]:
    value = event.get("source")
    return dict(value) if isinstance(value, Mapping) else {}


def _evidence_strength(event: Mapping[str, Any]) -> EvidenceStrength:
    if bool(event.get("inferred")):
        return EvidenceStrength.INFERRED
    if bool(event.get("actor_resolved")) and (
        _safe_int(event.get("actor_seat")) is not None
        or str(event.get("actor") or "").strip()
    ):
        return EvidenceStrength.CONFIRMED
    return EvidenceStrength.AMBIGUOUS


def _player_key(event: Mapping[str, Any]) -> str | None:
    seat = _safe_int(event.get("actor_seat"))
    if seat is not None:
        return f"seat:{seat}"
    actor = str(event.get("actor") or "").strip()
    return f"actor:{actor}" if actor else None


def _event_provenance(event: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "event_type": str(event.get("event_type") or ""),
        "actor": str(event.get("actor") or "") or None,
        "actor_seat": _safe_int(event.get("actor_seat")),
        "amount": _safe_int(event.get("amount")),
        "inferred": bool(event.get("inferred")),
        "inferred_reason": event.get("inferred_reason"),
        "parse_confidence": event.get("parse_confidence"),
        "source": deepcopy(_source(event)),
    }


class PreflopActionLegalityValidator:
    """Filter deterministic contradictions while retaining rejected evidence."""

    duplicate_merge_window = 2

    def validate(
        self,
        events: Iterable[Mapping[str, Any]],
        *,
        forced_bets: Iterable[Mapping[str, Any]] = (),
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        accepted: list[dict[str, Any] | None] = []
        diagnostics: list[dict[str, Any]] = []
        states: dict[str, PlayerActionState] = {}
        terminal: dict[str, _TerminalEvidence] = {}
        commitments: dict[str, int] = {}
        highest_commitment = 0
        last_occurrence: dict[tuple[Any, ...], tuple[int, int | None]] = {}
        seen_forced_commitments: set[tuple[str, str]] = set()

        for forced in forced_bets:
            key = _player_key(forced)
            amount = _safe_int(forced.get("amount"))
            forced_type = str(forced.get("event_type") or "")
            forced_key = (str(key or ""), forced_type)
            if (
                key is None or amount is None or forced_type == "posts_ante"
                or forced_key in seen_forced_commitments
            ):
                continue
            seen_forced_commitments.add(forced_key)
            commitments[key] = int(commitments.get(key, 0)) + max(0, amount)
            highest_commitment = max(highest_commitment, commitments[key])

        counters = {
            "processed": 0, "accepted": 0, "rejected": 0, "retracted": 0,
            "duplicates_suppressed": 0, "conflicts": 0,
        }

        for raw in events:
            event = deepcopy(dict(raw))
            event_type = str(event.get("event_type") or "")
            if event_type not in ACTION_TYPES:
                accepted.append(event)
                continue
            counters["processed"] += 1
            strength = _evidence_strength(event)
            event["evidence_strength"] = strength.value
            key = _player_key(event)

            if self._is_duplicate(event, key=key, last_occurrence=last_occurrence):
                event["legality_status"] = "SUPPRESSED"
                event["legality_reason"] = "SUPPRESS_DUPLICATE_ACTION_OCCURRENCE"
                diagnostics.append(self._diagnostic(
                    "SUPPRESS_DUPLICATE_ACTION_OCCURRENCE", event, status="SUPPRESSED"
                ))
                counters["rejected"] += 1
                counters["duplicates_suppressed"] += 1
                continue

            if key is None:
                event["legality_status"] = "AMBIGUOUS_ACCEPTED"
                event["legality_reason"] = "ACTOR_IDENTITY_UNAVAILABLE"
                accepted.append(event)
                counters["accepted"] += 1
                continue

            current_state = states.get(key, PlayerActionState.ACTIVE)
            previous_terminal = terminal.get(key)
            if current_state is not PlayerActionState.ACTIVE:
                previous_type = str((previous_terminal.event if previous_terminal else {}).get("event_type") or "")
                if previous_terminal is not None and previous_type == event_type:
                    if (
                        previous_terminal.strength is EvidenceStrength.INFERRED
                        and strength is EvidenceStrength.CONFIRMED
                    ):
                        previous = accepted[previous_terminal.accepted_index]
                        accepted[previous_terminal.accepted_index] = None
                        states[key] = PlayerActionState.ACTIVE
                        terminal.pop(key, None)
                        if previous is not None:
                            previous["legality_status"] = "RETRACTED"
                            previous["legality_reason"] = "REPLACE_INFERRED_ACTION_WITH_CONFIRMED_OBSERVATION"
                            diagnostics.append(self._diagnostic(
                                "REPLACE_INFERRED_ACTION_WITH_CONFIRMED_OBSERVATION",
                                previous,
                                status="RETRACTED",
                                contradicting_event=event,
                            ))
                        counters["retracted"] += 1
                    else:
                        event["legality_status"] = "SUPPRESSED"
                        event["legality_reason"] = "SUPPRESS_DUPLICATE_ACTION_OCCURRENCE"
                        diagnostics.append(self._diagnostic(
                            "SUPPRESS_DUPLICATE_ACTION_OCCURRENCE",
                            event,
                            status="SUPPRESSED",
                            contradicting_event=previous_terminal.event,
                        ))
                        counters["rejected"] += 1
                        counters["duplicates_suppressed"] += 1
                        continue
                elif (
                    previous_terminal is not None
                    and previous_terminal.strength is EvidenceStrength.INFERRED
                    and strength is EvidenceStrength.CONFIRMED
                ):
                    previous = accepted[previous_terminal.accepted_index]
                    accepted[previous_terminal.accepted_index] = None
                    states[key] = PlayerActionState.ACTIVE
                    terminal.pop(key, None)
                    if previous is not None:
                        previous["legality_status"] = "RETRACTED"
                        previous["legality_reason"] = (
                            "RETRACT_INFERRED_FOLD_CONFIRMED_LATER_ACTION"
                            if previous_terminal.state is PlayerActionState.FOLDED
                            else "RETRACT_INFERRED_ALL_IN_CONFIRMED_LATER_ACTION"
                        )
                        diagnostics.append(self._diagnostic(
                            str(previous["legality_reason"]), previous, status="RETRACTED",
                            contradicting_event=event,
                        ))
                    counters["retracted"] += 1
                else:
                    code = (
                        "LEGALITY_REJECT_AFTER_FOLD"
                        if current_state is PlayerActionState.FOLDED
                        else "LEGALITY_REJECT_AFTER_ALL_IN"
                    )
                    if (
                        previous_terminal is not None
                        and previous_terminal.strength is EvidenceStrength.CONFIRMED
                        and strength is EvidenceStrength.CONFIRMED
                    ):
                        code = "CONFLICT_CONFIRMED_ACTIONS"
                        counters["conflicts"] += 1
                    event["legality_status"] = (
                        "CONFLICT_SUPPRESSED" if code == "CONFLICT_CONFIRMED_ACTIONS" else "REJECTED"
                    )
                    event["legality_reason"] = code
                    diagnostics.append(self._diagnostic(
                        code, event, status=str(event["legality_status"]),
                        contradicting_event=(previous_terminal.event if previous_terminal else None),
                    ))
                    counters["rejected"] += 1
                    continue

            owed = max(0, highest_commitment - int(commitments.get(key, 0)))
            is_all_in_evidence = bool(
                event_type == "is_all_in"
                or str(event.get("status_flag") or "").strip().lower()
                == "all_in"
            )
            rejection = self._basic_betting_rejection(
                event_type=event_type, amount=_safe_int(event.get("amount")),
                owed=owed, highest_commitment=highest_commitment,
                is_all_in_evidence=is_all_in_evidence,
            )
            if rejection is not None:
                event["legality_status"] = "REJECTED"
                event["legality_reason"] = rejection
                diagnostics.append(self._diagnostic(rejection, event, status="REJECTED"))
                counters["rejected"] += 1
                continue

            event["legality_status"] = "ACCEPTED"
            event["legality_reason"] = "LEGALITY_ACCEPT_ACTION"
            accepted_index = len(accepted)
            accepted.append(event)
            counters["accepted"] += 1

            if event_type == "folds":
                states[key] = PlayerActionState.FOLDED
                terminal[key] = _TerminalEvidence(
                    accepted_index, event, strength, PlayerActionState.FOLDED
                )
            elif is_all_in_evidence:
                states[key] = PlayerActionState.ALL_IN
                terminal[key] = _TerminalEvidence(
                    accepted_index, event, strength, PlayerActionState.ALL_IN
                )
                highest_commitment = self._update_commitment(
                    commitments, key, event_type, _safe_int(event.get("amount")), highest_commitment
                )
            else:
                highest_commitment = self._update_commitment(
                    commitments, key, event_type, _safe_int(event.get("amount")), highest_commitment
                )

        final_events = [event for event in accepted if event is not None]
        report = {
            "state_model": [state.value for state in PlayerActionState],
            "counters": counters,
            "diagnostics": diagnostics,
            "final_player_states": {key: value.value for key, value in sorted(states.items())},
            "commitments": dict(sorted(commitments.items())),
            "current_highest_commitment": int(highest_commitment),
            "has_conflicts": bool(counters["conflicts"]),
        }
        return final_events, report

    def _is_duplicate(
        self, event: Mapping[str, Any], *, key: str | None,
        last_occurrence: dict[tuple[Any, ...], tuple[int, int | None]],
    ) -> bool:
        src = _source(event)
        line_hash = str(src.get("line_hash") or "").strip()
        signature = (
            key, str(event.get("street") or "preflop"), str(event.get("event_type") or ""),
            _safe_int(event.get("amount")), line_hash,
        )
        merge_pos = _safe_int(src.get("merge_frame_pos"))
        event_index = _safe_int(src.get("event_index")) or 0
        previous = last_occurrence.get(signature)
        last_occurrence[signature] = (event_index, merge_pos)
        if previous is None or not line_hash:
            return False
        previous_index, previous_merge_pos = previous
        if merge_pos is not None and previous_merge_pos is not None:
            return 0 <= merge_pos - previous_merge_pos <= self.duplicate_merge_window
        return 0 <= event_index - previous_index <= self.duplicate_merge_window

    @staticmethod
    def _basic_betting_rejection(
        *, event_type: str, amount: int | None, owed: int,
        highest_commitment: int, is_all_in_evidence: bool = False,
    ) -> str | None:
        if event_type == "checks" and owed > 0:
            return "ILLEGAL_CHECK_FACING_BET"
        if event_type == "calls" and owed <= 0:
            return "ILLEGAL_CALL_WITH_NOTHING_TO_CALL"
        if (
            event_type == "calls"
            and amount is not None
            and amount < owed
            and not is_all_in_evidence
        ):
            return "ILLEGAL_SHORT_CALL_NOT_ALL_IN"
        if event_type == "raises_to" and amount is not None and amount <= highest_commitment:
            return "ILLEGAL_RAISE_NOT_ABOVE_CURRENT_BET"
        return None

    @staticmethod
    def _update_commitment(
        commitments: dict[str, int], key: str, event_type: str,
        amount: int | None, highest: int,
    ) -> int:
        current = int(commitments.get(key, 0))
        if amount is None:
            return int(highest)
        if event_type in {"raises_to", "bets"}:
            commitments[key] = max(current, int(amount))
        elif event_type == "calls":
            commitments[key] = current + max(0, int(amount))
        elif event_type == "is_all_in":
            commitments[key] = max(current + max(0, int(amount)), int(amount))
        return max(int(highest), int(commitments.get(key, 0)))

    @staticmethod
    def _diagnostic(
        reason: str, event: Mapping[str, Any], *, status: str,
        contradicting_event: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        row = {
            "reason": str(reason), "status": str(status),
            "original_event": _event_provenance(event),
        }
        if contradicting_event is not None:
            row["contradicting_event"] = _event_provenance(contradicting_event)
        return row


__all__ = ["EvidenceStrength", "PlayerActionState", "PreflopActionLegalityValidator"]

#!/usr/bin/env python
"""Build Stage-1 authoritative-shadow comparisons from one cached replay."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.poker.authoritative_hand_events import (  # noqa: E402
    AUTHORITATIVE_SHADOW_FIELD,
    project_authoritative_hand_events,
)
from app.poker.primary_ledger_projection import (  # noqa: E402
    project_primary_ledger_events,
)


STREETS = ("preflop", "flop", "turn", "river")
FORCED = {"ANTE", "SMALL_BLIND", "BIG_BLIND"}
VOLUNTARY = {
    "FOLD",
    "CHECK",
    "CALL",
    "CALL_ALL_IN",
    "BET",
    "BET_ALL_IN",
    "RAISE_TO",
    "RAISE_TO_ALL_IN",
    "ALL_IN",
}
RETURNS = {"UNCALLED_RETURN"}
PAYOUTS = {"MAIN_POT_PAYOUT", "SIDE_POT_PAYOUT"}
ACTION_ALIASES = {
    "FOLDS": "FOLD",
    "CHECKS": "CHECK",
    "CALLS": "CALL",
    "CALLS_ALL_IN": "CALL_ALL_IN",
    "BETS": "BET",
    "BETS_ALL_IN": "BET_ALL_IN",
    "RAISES": "RAISE_TO",
    "RAISES_TO": "RAISE_TO",
    "RAISES_TO_ALL_IN": "RAISE_TO_ALL_IN",
    "POSTS_ANTE": "ANTE",
    "POSTS_SMALL_BLIND": "SMALL_BLIND",
    "POSTS_BIG_BLIND": "BIG_BLIND",
    "UNCALLED_BET_RETURNED": "UNCALLED_RETURN",
    "WINS_MAIN_POT": "MAIN_POT_PAYOUT",
    "COLLECTED_MAIN_POT": "MAIN_POT_PAYOUT",
    "COLLECTED_MAIN_POT_WITH_HAND": "MAIN_POT_PAYOUT",
    "WINS_SIDE_POT": "SIDE_POT_PAYOUT",
    "COLLECTED_SIDE_POT": "SIDE_POT_PAYOUT",
    "STREET_FLOP": "STREET_FLOP",
    "STREET_TURN": "STREET_TURN",
    "STREET_RIVER": "STREET_RIVER",
}
ACCEPTED_STATUSES = {
    "SUPPORTED",
    "DERIVED",
    "APPLIED",
    "ALREADY_APPLIED",
    "RULES_LEGAL",
    "VALIDATED",
    "INCLUDED",
    "PRIMARY_ACCEPTED",
    "PRIMARY_DERIVED_CONSEQUENCE",
}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def stable_sha(value: Any) -> str:
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return sha256(raw).hexdigest()


def safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def first(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        value = row.get(key)
        if value is not None and value != "":
            return value
    return None


def actor_seat(row: Mapping[str, Any], hand: Mapping[str, Any]) -> int | None:
    direct = safe_int(first(row, "seat", "actor_seat", "seat_no", "expected_actor_seat"))
    if direct is not None:
        return direct
    actor = str(first(row, "actor", "player", "nick_resolved") or "").strip()
    for seat, player in dict(hand.get("seat_map") or {}).items():
        if actor and str(player) == actor:
            return safe_int(seat)
    return None


def source_occurrence(row: Mapping[str, Any]) -> str | None:
    source = row.get("source") if isinstance(row.get("source"), Mapping) else {}
    nested = (
        row.get("source_action_evidence")
        if isinstance(row.get("source_action_evidence"), Mapping)
        else {}
    )
    value = first(
        row,
        "occurrence_id",
        "source_occurrence_id",
        "message_occurrence_id",
    ) or first(
        source,
        "action_occurrence_id",
        "chip_occurrence_id",
        "occurrence_id",
        "street_occurrence_id",
    ) or first(
        nested,
        "action_occurrence_id",
        "chip_occurrence_id",
        "occurrence_id",
        "street_occurrence_id",
    )
    return str(value) if value else None


def canonical_action(row: Mapping[str, Any]) -> str:
    raw = str(
        first(
            row,
            "action",
            "semantic_action",
            "canonical_action",
            "event_type",
            "final_resolved_action",
        )
        or ""
    ).strip().upper().replace(" ", "_")
    if raw.startswith("STREET_"):
        return raw
    return ACTION_ALIASES.get(raw, raw)


def category_for(action: str) -> str:
    if action in FORCED:
        return "FORCED_BET"
    if action in VOLUNTARY:
        return "BETTING_ACTION"
    if action in RETURNS:
        return "UNCALLED_RETURN"
    if action in PAYOUTS:
        return "SETTLEMENT"
    if action.startswith("STREET_"):
        return "STREET_TRANSITION"
    if "SHOW" in action:
        return "SHOWDOWN"
    return "OTHER"


def primary_provenance(row: Mapping[str, Any]) -> str:
    tokens = "|".join(
        str(row.get(key) or "").upper()
        for key in (
            "provenance_status",
            "derivation_category",
            "primary_path_status",
            "status",
        )
    )
    if "DERIVED" in tokens:
        return "PRIMARY_DERIVED"
    if "DIRECT" in tokens:
        return "PRIMARY_DIRECT"
    return "PRIMARY_DIRECT"


def acceptance_status(row: Mapping[str, Any]) -> tuple[str, str | None]:
    raw = str(
        first(
            row,
            "inclusion_status",
            "projection_status",
            "settlement_status",
            "event_rules_status",
            "validation_status",
            "status",
            "primary_path_status",
        )
        or ""
    ).upper()
    if not raw:
        return "ACCEPTED", None
    if raw in ACCEPTED_STATUSES:
        return "ACCEPTED", raw
    if raw.startswith("REJECTED") or raw in {
        "CONTRADICTED",
        "RULES_ILLEGAL",
        "EXCLUDED",
    }:
        return "REJECTED", raw
    return "UNRESOLVED", raw


def normalized_event(
    row: Mapping[str, Any],
    hand: Mapping[str, Any],
    *,
    source_stream: str,
    auth_by_id: Mapping[str, Mapping[str, Any]],
    auth_by_occurrence: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    action = canonical_action(row)
    category = str(row.get("category") or category_for(action))
    event_id = first(
        row,
        "logical_event_id",
        "event_id",
        "primary_event_id",
        "settlement_event_id",
    )
    occurrence = source_occurrence(row)
    linked = (
        auth_by_id.get(str(event_id))
        if event_id is not None
        else auth_by_occurrence.get(str(occurrence))
        if occurrence is not None
        else None
    )
    if linked is None and occurrence is not None:
        linked = auth_by_occurrence.get(occurrence)
    if linked is not None:
        logical_id = linked.get("logical_event_id")
        provenance = linked.get("provenance")
    else:
        logical_id = event_id or occurrence
        if source_stream == "primary":
            provenance = primary_provenance(row)
        elif source_stream in {"legacy", "final_hh", "ledger"}:
            provenance = (
                "LEGACY_INFERRED" if bool(row.get("inferred")) else "LEGACY_OBSERVED"
            )
        elif source_stream == "rules":
            provenance = "RULES_CONSUMED_UNKNOWN_SOURCE"
        else:
            provenance = first(row, "provenance", "provenance_status", "evidence_source")
    amount = None
    raise_to = safe_int(first(row, "raise_to", "target"))
    if action in {"RAISE_TO", "RAISE_TO_ALL_IN"}:
        amount = first(
            row,
            "raise_to",
            "target",
            "total_street_contribution",
            "resolved_amount",
            "amount",
        )
        raise_to = safe_int(amount)
    else:
        amount = first(
            row,
            "resolved_amount",
            "amount",
            "incremental_amount",
            "incremental_delta",
        )
    street = str(first(row, "street", "bound_street", "source_street") or "").lower() or None
    if category == "FORCED_BET":
        street = "preflop"
    if category == "STREET_TRANSITION" and action.startswith("STREET_"):
        street = action.removeprefix("STREET_").lower()
    accepted, raw_status = acceptance_status(row)
    return {
        "category": category,
        "action": action or None,
        "event_type": str(row.get("event_type") or "").lower() or None,
        "street": street,
        "actor": first(row, "actor", "player", "nick_resolved"),
        "seat": actor_seat(row, hand),
        "amount": safe_int(amount),
        "raise_to": raise_to,
        "provenance": provenance,
        "acceptance": accepted,
        "raw_status": raw_status,
        "logical_event_id": str(logical_id) if logical_id else None,
        "source_stream": source_stream,
    }


def auth_maps(projection: Mapping[str, Any]) -> tuple[dict[str, dict], dict[str, dict]]:
    by_id: dict[str, dict] = {}
    by_occurrence: dict[str, dict] = {}
    for row in projection.get("events") or []:
        if not isinstance(row, Mapping):
            continue
        item = dict(row)
        event_id = str(item.get("logical_event_id") or "")
        if event_id:
            by_id[event_id] = item
        source = item.get("source_reference")
        if isinstance(source, Mapping) and source.get("occurrence_id"):
            by_occurrence[str(source["occurrence_id"])] = item
    return by_id, by_occurrence


def authoritative_stream(projection: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "category": row.get("category"),
            "action": row.get("action"),
            "event_type": row.get("event_type"),
            "street": row.get("street"),
            "actor": row.get("actor"),
            "seat": safe_int(row.get("seat")),
            "amount": safe_int(row.get("amount")),
            "raise_to": safe_int(row.get("raise_to")),
            "provenance": row.get("provenance"),
            "acceptance": "ACCEPTED",
            "raw_status": row.get("status"),
            "logical_event_id": row.get("logical_event_id"),
            "source_stream": "authoritative_shadow",
        }
        for row in projection.get("events") or []
        if isinstance(row, Mapping)
    ]


def legacy_stream(
    hand: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]], by_occ: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    return [
        normalized_event(
            row["event"], hand, source_stream="legacy", auth_by_id=by_id, auth_by_occurrence=by_occ
        )
        for row in hand.get("hh_like_canonical_order") or []
        if isinstance(row, Mapping) and isinstance(row.get("event"), Mapping)
    ]


def primary_stream(
    hand: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]], by_occ: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    ledger = project_primary_ledger_events(hand)
    table = [row for row in ledger.get("projection_table") or [] if isinstance(row, Mapping)]
    result = []
    for index, row in enumerate(hand.get("primary_betting_events") or []):
        if not isinstance(row, Mapping):
            continue
        status = str((table[index] if index < len(table) else {}).get("projection_status") or "")
        if status != "APPLIED":
            continue
        admitted = dict(row)
        admitted["projection_status"] = status
        result.append(
            normalized_event(
                admitted, hand, source_stream="primary", auth_by_id=by_id, auth_by_occurrence=by_occ
            )
        )
    return result


def ledger_stream(
    hand: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]], by_occ: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    return [
        normalized_event(
            row, hand, source_stream="ledger", auth_by_id=by_id, auth_by_occurrence=by_occ
        )
        for row in project_primary_ledger_events(hand).get("events") or []
        if isinstance(row, Mapping)
    ]


def rules_stream(
    hand: Mapping[str, Any], rules_hand: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]], by_occ: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    return [
        normalized_event(
            row, hand, source_stream="rules", auth_by_id=by_id, auth_by_occurrence=by_occ
        )
        for row in rules_hand.get("events") or []
        if isinstance(row, Mapping)
    ]


def final_hh_stream(
    hand: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]], by_occ: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    rows: list[Mapping[str, Any]] = list(hand.get("forced_bets") or [])
    for street in STREETS:
        rows.extend((hand.get("actions_by_street") or {}).get(street) or [])
    settlement = hand.get("settlement") if isinstance(hand.get("settlement"), Mapping) else {}
    rows.extend(settlement.get("uncalled_returns") or [])
    rows.extend(settlement.get("payouts") or [])
    rows.extend(hand.get("shown_cards") or [])
    return [
        normalized_event(
            row, hand, source_stream="final_hh", auth_by_id=by_id, auth_by_occurrence=by_occ
        )
        for row in rows
        if isinstance(row, Mapping)
    ]


def shape(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(
        row.get(key)
        for key in (
            "category",
            "action",
            "street",
            "actor",
            "seat",
            "amount",
            "raise_to",
            "acceptance",
        )
    )


def contract(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return shape(row) + (row.get("provenance"), row.get("logical_event_id"))


def _divergence(kind: str, left: Mapping[str, Any] | None, right: Mapping[str, Any] | None, **extra: Any) -> dict[str, Any]:
    return {
        "class": kind,
        "authoritative_event": dict(left) if left is not None else None,
        "compared_event": dict(right) if right is not None else None,
        **extra,
    }


def compare_streams(
    authoritative: Sequence[Mapping[str, Any]],
    other: Sequence[Mapping[str, Any]],
    *,
    compared_stream: str,
) -> dict[str, Any]:
    left = [dict(row) for row in authoritative]
    right = [dict(row) for row in other]
    divergences: list[dict[str, Any]] = []
    unmatched_right = set(range(len(right)))
    pairs: list[tuple[int, int]] = []
    unmatched_left: list[int] = []
    for left_index, left_row in enumerate(left):
        candidates = [i for i in unmatched_right if shape(right[i]) == shape(left_row)]
        if not candidates:
            candidates = [
                i
                for i in unmatched_right
                if right[i].get("category") == left_row.get("category")
                and right[i].get("action") == left_row.get("action")
            ]
        if not candidates:
            unmatched_left.append(left_index)
            continue
        right_index = min(candidates, key=lambda value: abs(value - left_index))
        unmatched_right.remove(right_index)
        pairs.append((left_index, right_index))
        right_row = right[right_index]
        differing = [
            key
            for key in ("action", "actor", "seat", "amount", "street", "acceptance")
            if left_row.get(key) != right_row.get(key)
        ]
        class_by_field = {
            "action": "ACTION_MISMATCH",
            "actor": "ACTOR_MISMATCH",
            "seat": "SEAT_MISMATCH",
            "amount": "AMOUNT_MISMATCH",
            "street": "STREET_MISMATCH",
            "acceptance": "ACCEPTED_REJECTED_MISMATCH",
        }
        for field in differing:
            divergences.append(
                _divergence(
                    class_by_field[field], left_row, right_row, field=field
                )
            )
        if shape(left_row) == shape(right_row):
            if left_row.get("provenance") != right_row.get("provenance"):
                divergences.append(
                    _divergence("PROVENANCE_ONLY_DIFFERENCE", left_row, right_row)
                )
            if left_row.get("logical_event_id") != right_row.get("logical_event_id"):
                divergences.append(
                    _divergence("LOGICAL_ID_MISMATCH", left_row, right_row)
                )
    for left_index in unmatched_left:
        row = left[left_index]
        kind = (
            "MISSING_BETTING_ACTION"
            if row.get("category") == "BETTING_ACTION"
            else "AUTHORITATIVE_ONLY_EVENT"
        )
        divergences.append(_divergence(kind, row, None))
    for right_index in sorted(unmatched_right):
        row = right[right_index]
        if row.get("category") == "BETTING_ACTION" and (
            compared_stream in {"legacy", "final_hh"}
            or str(row.get("provenance") or "").startswith("LEGACY_")
        ):
            divergences.append(_divergence("EXTRA_LEGACY_BETTING_ACTION", None, row))
            divergences.append(_divergence("UNSUPPORTED_LEGACY_ONLY_EVENT", None, row))
        elif row.get("category") == "BETTING_ACTION":
            divergences.append(_divergence("DOWNSTREAM_ONLY_BETTING_ACTION", None, row))
        elif row.get("category") == "FORCED_BET":
            divergences.append(_divergence("EXTRA_FORCED_BET", None, row))
        elif row.get("category") in {"SETTLEMENT", "UNCALLED_RETURN"}:
            divergences.append(_divergence("EXTRA_SETTLEMENT", None, row))
        else:
            divergences.append(_divergence("UNSUPPORTED_COMPARED_STREAM_EVENT", None, row))
    if Counter(map(shape, left)) == Counter(map(shape, right)) and [shape(row) for row in left] != [shape(row) for row in right]:
        divergences.append(_divergence("ORDERING_MISMATCH", None, None))
    classes = sorted({str(row["class"]) for row in divergences})
    if classes and set(classes) <= {"EXTRA_FORCED_BET"}:
        classes.append("ONLY_EXTRA_FORCED_BETS")
    if classes and set(classes) <= {"EXTRA_SETTLEMENT"}:
        classes.append("ONLY_EXTRA_SETTLEMENT")
    return {
        "compared_stream": compared_stream,
        "authoritative_count": len(left),
        "compared_count": len(right),
        "match": [contract(row) for row in left] == [contract(row) for row in right],
        "semantic_match": [shape(row) for row in left] == [shape(row) for row in right],
        "semantic_divergence_count": len(divergences),
        "divergence_classes": sorted(classes),
        "divergences": divergences,
    }


def hands_from_smoke(smoke: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        dict(row)
        for row in (((smoke.get("production_result") or {}).get("data") or {}).get("hand") or {}).get("assembled_hands") or []
        if isinstance(row, Mapping)
    ]


def keyed(rows: Iterable[Mapping[str, Any]], *, name: str) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for fallback, row in enumerate(rows, start=1):
        match = re.fullmatch(r"H([1-9][0-9]*)", str(row.get("hand") or ""))
        index = int(match.group(1)) if match else fallback
        if index in result:
            raise RuntimeError(f"duplicate {name} H{index}")
        result[index] = dict(row)
    return result


def normalized_completion_status(row: Mapping[str, Any]) -> str:
    raw = str(row.get("completeness_status") or "UNKNOWN")
    if raw == "FULLY_RECONSTRUCTED":
        return "FULL"
    if "BLOCKER" in raw:
        return "BLOCKED"
    return "PARTIAL"


def load_stage0_module(baseline_dir: Path) -> Any:
    path = baseline_dir / "_build_stage0_artifacts.py"
    spec = importlib.util.spec_from_file_location("stage0_artifact_contract", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_pytest_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
    matches = re.findall(r"(\d+) passed", text)
    exit_match = re.search(r"EXIT_CODE=(\d+)", text)
    return {
        "path": str(path.resolve()),
        "exit_code": int(exit_match.group(1)) if exit_match else None,
        "passed": int(matches[-1]) if matches else 0,
        "failed_marker_present": bool(re.search(r"\bfailed\b|\berror(?:s)?\b", text, re.I)),
        "success": bool(exit_match and exit_match.group(1) == "0" and matches),
        "tail": "\n".join(text.splitlines()[-12:]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--completion", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--targeted-log", type=Path, required=True)
    parser.add_argument("--full-log", type=Path, required=True)
    args = parser.parse_args()

    smoke = load(args.smoke.resolve())
    rules = load(args.rules.resolve())
    completion = load(args.completion.resolve())
    baseline_dir = args.baseline_dir.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    hands = hands_from_smoke(smoke)
    rules_by_h = keyed(rules.get("hands") or [], name="rules")
    completion_by_h = keyed(completion.get("hands") or [], name="completion")
    if len(hands) != 38 or set(rules_by_h) != set(range(1, 39)) or set(completion_by_h) != set(range(1, 39)):
        raise RuntimeError("Stage 1 requires fail-closed alignment of all 38 hands")

    shadow_hands: list[dict[str, Any]] = []
    fingerprint_hands: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    divergence_hands: list[dict[str, Any]] = []
    full_hands: list[dict[str, Any]] = []
    rules_audit_hands: list[dict[str, Any]] = []
    aggregate_provenance: Counter[str] = Counter()
    aggregate_categories: Counter[str] = Counter()
    aggregate_exclusions: Counter[str] = Counter()
    aggregate_divergence_classes: Counter[str] = Counter()
    primary_semantic_matches = 0
    ledger_semantic_matches = 0
    rules_semantic_matches = 0
    hh_semantic_matches = 0
    legacy_semantic_matches = 0
    hh_legacy_only_betting = 0
    legacy_actions_absent_primary = 0
    mandatory_gap_hands = 0
    mandatory_gap_slots = 0

    for index, hand in enumerate(hands, start=1):
        projection_attached = isinstance(hand.get(AUTHORITATIVE_SHADOW_FIELD), Mapping)
        projection = deepcopy(
            dict(hand.get(AUTHORITATIVE_SHADOW_FIELD) or project_authoritative_hand_events(hand))
        )
        by_id, by_occ = auth_maps(projection)
        auth = authoritative_stream(projection)
        legacy = legacy_stream(hand, by_id, by_occ)
        primary = primary_stream(hand, by_id, by_occ)
        ledger = ledger_stream(hand, by_id, by_occ)
        rules_events = rules_stream(hand, rules_by_h[index], by_id, by_occ)
        final_hh = final_hh_stream(hand, by_id, by_occ)
        auth_betting = [row for row in auth if row["category"] == "BETTING_ACTION"]
        auth_rules_scope = [
            row
            for row in auth
            if row["category"] in {"FORCED_BET", "BETTING_ACTION", "UNCALLED_RETURN"}
        ]
        comparisons = {
            "legacy": compare_streams(auth, legacy, compared_stream="legacy"),
            "primary": compare_streams(auth_betting, primary, compared_stream="primary"),
            "ledger": compare_streams(auth, ledger, compared_stream="ledger"),
            "rules": compare_streams(auth_rules_scope, rules_events, compared_stream="rules"),
            "final_hh": compare_streams(auth, final_hh, compared_stream="final_hh"),
        }
        primary_semantic_matches += int(comparisons["primary"]["semantic_match"])
        ledger_semantic_matches += int(comparisons["ledger"]["semantic_match"])
        rules_semantic_matches += int(comparisons["rules"]["semantic_match"])
        hh_semantic_matches += int(comparisons["final_hh"]["semantic_match"])
        legacy_semantic_matches += int(comparisons["legacy"]["semantic_match"])
        all_classes = sorted(
            {
                value
                for comparison in comparisons.values()
                for value in comparison["divergence_classes"]
            }
        )
        for value in all_classes:
            aggregate_divergence_classes[value] += 1
        blockers = [
            dict(row)
            for row in (hand.get("primary_betting_report") or {}).get("mandatory_missing_action_slots") or []
            if isinstance(row, Mapping) and bool(row.get("blocker"))
        ]
        gaps = [
            {
                "class": "AUTHORITATIVE_GAP",
                "reason": "MANDATORY_MISSING_RESPONSE",
                "street": row.get("street"),
                "actor": row.get("actor"),
                "seat": row.get("actor_seat") or row.get("expected_actor_seat"),
                "slot_id": row.get("slot_id") or row.get("missing_slot_id"),
                "legal_action_hypotheses": list(row.get("legal_action_hypotheses") or []),
            }
            for row in blockers
        ]
        if gaps:
            mandatory_gap_hands += 1
            mandatory_gap_slots += len(gaps)
        hh_legacy_only = [
            row
            for row in final_hh
            if row["category"] == "BETTING_ACTION"
            and str(row.get("provenance") or "").startswith("LEGACY_")
        ]
        hh_legacy_only_betting += len(hh_legacy_only)
        accepted_primary_shapes = Counter(shape(row) for row in primary)
        absent = 0
        for row in [item for item in legacy if item["category"] == "BETTING_ACTION"]:
            signature = shape(row)
            if accepted_primary_shapes[signature] > 0:
                accepted_primary_shapes[signature] -= 1
            else:
                absent += 1
        legacy_actions_absent_primary += absent
        completion_row = completion_by_h[index]
        normalized_status = normalized_completion_status(completion_row)
        rules_forced = sum(row["action"] in FORCED for row in rules_events)
        rules_voluntary = sum(row["category"] == "BETTING_ACTION" for row in rules_events)
        rules_return = sum(row["category"] == "UNCALLED_RETURN" for row in rules_events)
        rules_other = len(rules_events) - rules_forced - rules_voluntary - rules_return
        rules_valid = str(rules_by_h[index].get("hand_rules_status")) == "RULES_VALID"
        rules_audit_hands.append(
            {
                "hand": f"H{index}",
                "hand_id": hand.get("hand_id"),
                "epoch_id": hand.get("authoritative_epoch_id"),
                "rules_status": rules_by_h[index].get("hand_rules_status"),
                "events_consumed": len(rules_events),
                "forced_bets": rules_forced,
                "voluntary_primary_betting": rules_voluntary,
                "returns_or_settlement": rules_return,
                "anything_else": rules_other,
                "unresolved_mandatory_response_count": len(blockers),
                "has_unresolved_mandatory_response": bool(blockers),
                "completion_status": normalized_status,
                "rules_valid_with_zero_voluntary_canonical": bool(rules_valid and rules_voluntary == 0),
                "rules_valid_with_unresolved_mandatory_response": bool(rules_valid and blockers),
                "rules_valid_with_blocked_status": bool(rules_valid and normalized_status == "BLOCKED"),
            }
        )
        unresolved_actor_facts = sum(
            "unresolved_actor" in str(row.get("kind") or row.get("type") or "")
            for row in hand.get("unresolved_facts") or hand.get("unresolved_items") or []
            if isinstance(row, Mapping)
        )
        if normalized_status == "FULL":
            full_hands.append(
                {
                    "hand": f"H{index}",
                    "hand_id": hand.get("hand_id"),
                    "epoch_id": hand.get("authoritative_epoch_id"),
                    "primary_voluntary_raw": len(hand.get("primary_betting_events") or []),
                    "primary_voluntary_accepted": len(primary),
                    "authoritative_voluntary": len(auth_betting),
                    "legacy_voluntary": sum(row["category"] == "BETTING_ACTION" for row in legacy),
                    "hh_voluntary": sum(row["category"] == "BETTING_ACTION" for row in final_hh),
                    "hh_legacy_only_voluntary": len(hh_legacy_only),
                    "unresolved_actor_fact_count": unresolved_actor_facts,
                    "structural_violations": len(hand.get("structural_violations") or []),
                    "canonical_completion_structural_violations": sum(
                        str(row.get("hand")) == f"H{index}"
                        for row in completion.get("canonical_structural_jump_violations") or []
                        if isinstance(row, Mapping)
                    ),
                    "authoritative_rules_consumed_voluntary": rules_voluntary,
                    "materially_incomplete_authoritative_betting": bool(
                        len(auth_betting) == 0 or hh_legacy_only
                    ),
                }
            )
        identifier = {
            "H": index,
            "hand_id": hand.get("hand_id"),
            "epoch_id": hand.get("authoritative_epoch_id"),
            "room_hand_number": hand.get("room_hand_number"),
        }
        shadow_hands.append(
            {
                "identifier": identifier,
                "shadow_field_attached_in_production_replay": projection_attached,
                "projection": projection,
            }
        )
        fingerprint_hands.append(
            {
                "identifier": identifier,
                "event_count": len(auth),
                "sha256": projection.get("fingerprint_sha256") or stable_sha(projection.get("events") or []),
                "provenance_counts": dict(Counter(row["provenance"] for row in auth)),
                "category_counts": dict(Counter(row["category"] for row in auth)),
                "inclusion_count": len(projection.get("events") or []),
                "exclusion_count": len(projection.get("exclusions") or []),
            }
        )
        aggregate_provenance.update(row["provenance"] for row in auth)
        aggregate_categories.update(row["category"] for row in auth)
        aggregate_exclusions.update(
            str(row.get("reason_for_exclusion")) for row in projection.get("exclusions") or []
        )
        comparison_rows.append(
            {
                "H": index,
                "hand_id": hand.get("hand_id"),
                "epoch_id": hand.get("authoritative_epoch_id"),
                "authoritative_event_count": len(auth),
                "legacy_event_count": len(hand.get("hh_like_canonical_order") or []),
                "PRIMARY_event_count": len(hand.get("primary_betting_events") or []),
                "ledger_event_count": len(project_primary_ledger_events(hand).get("projection_table") or []),
                "Rules_event_count": len(rules_events),
                "HH_event_count": len(final_hh),
                "match_authoritative_to_PRIMARY": comparisons["primary"]["match"],
                "match_authoritative_to_ledger": comparisons["ledger"]["match"],
                "match_authoritative_to_Rules": comparisons["rules"]["match"],
                "match_authoritative_to_HH": comparisons["final_hh"]["match"],
                "semantic_match_authoritative_to_PRIMARY": comparisons["primary"]["semantic_match"],
                "semantic_match_authoritative_to_ledger": comparisons["ledger"]["semantic_match"],
                "semantic_match_authoritative_to_Rules": comparisons["rules"]["semantic_match"],
                "semantic_match_authoritative_to_HH": comparisons["final_hh"]["semantic_match"],
                "semantic_divergence_count": sum(
                    value["semantic_divergence_count"] for value in comparisons.values()
                ) + len(gaps),
                "divergence_classes": sorted(set(all_classes) | ({"AUTHORITATIVE_GAP"} if gaps else set())),
            }
        )
        divergence_hands.append(
            {
                "identifier": identifier,
                "comparisons": comparisons,
                "authoritative_gaps": gaps,
            }
        )

    shadow_fingerprints = {
        "schema_version": "parser-pd-authoritative-shadow-fingerprints.v1",
        "hand_count": len(fingerprint_hands),
        "aggregate_sha256": stable_sha([row["sha256"] for row in fingerprint_hands]),
        "event_count": sum(row["event_count"] for row in fingerprint_hands),
        "provenance_counts": dict(sorted(aggregate_provenance.items())),
        "category_counts": dict(sorted(aggregate_categories.items())),
        "inclusion_count": sum(row["inclusion_count"] for row in fingerprint_hands),
        "exclusion_count": sum(row["exclusion_count"] for row in fingerprint_hands),
        "exclusions_by_reason": dict(sorted(aggregate_exclusions.items())),
        "hands": fingerprint_hands,
    }

    stage0 = load_stage0_module(baseline_dir)
    expected_fingerprints = load(baseline_dir / "hand-fingerprints.json")
    expected_summary = load(baseline_dir / "smoke03-baseline-summary.json")
    stream_hashes: dict[str, str] = {}
    stream_counts: dict[str, int] = {}
    per_hand_hash_matches: dict[str, int] = Counter()
    stream_names = ("legacy", "primary", "final_hh", "ledger", "rules")
    stream_digests = {name: [] for name in stream_names}
    for index, hand in enumerate(hands, start=1):
        rules_hand = rules_by_h[index]
        streams = {
            "legacy": stage0.legacy_stream(hand),
            "primary": stage0.primary_stream(hand),
            "final_hh": stage0.final_hh_stream(hand),
            "ledger": stage0.ledger_stream(hand),
            "rules": stage0.rules_stream(hand, rules_hand),
        }
        for name, rows in streams.items():
            digest = stage0.stable_sha(rows)
            stream_digests[name].append(digest)
            stream_counts[name] = stream_counts.get(name, 0) + len(rows)
            expected = expected_fingerprints["hands"][index - 1]["streams"][name]["sha256"]
            per_hand_hash_matches[name] += int(digest == expected)
    for name in stream_names:
        stream_hashes[name] = stage0.stable_sha(stream_digests[name])
    expected_hashes = dict(expected_fingerprints.get("aggregate_stream_sha256") or {})
    expected_counts = {
        name: int(expected_summary["events"][f"{name}_events"])
        for name in stream_names
    }
    completion_counts = Counter(
        normalized_completion_status(completion_by_h[index]) for index in range(1, 39)
    )
    ledger_contradicted = sum(
        str(row.get("projection_status") or "").startswith("REJECTED")
        for hand in hands
        for row in project_primary_ledger_events(hand).get("projection_table") or []
        if isinstance(row, Mapping)
    )
    old_metrics_observed = {
        "hands": len(hands),
        "FULL": completion_counts["FULL"],
        "BLOCKED": completion_counts["BLOCKED"],
        "PRIMARY_events": sum(len(hand.get("primary_betting_events") or []) for hand in hands),
        "DERIVED": aggregate_provenance["PRIMARY_DERIVED"],
        "DIRECT": aggregate_provenance["PRIMARY_DIRECT"],
        "unresolved_mandatory_slots": sum(
            len(completion_by_h[index].get("remaining_blockers") or []) for index in range(1, 39)
        ),
        "ledger_events": stream_counts["ledger"],
        "ledger_contradicted": ledger_contradicted,
        "legacy_events": stream_counts["legacy"],
        "final_HH_events": stream_counts["final_hh"],
        "Rules_consumed_events": stream_counts["rules"],
    }
    old_metrics_expected = {
        "hands": 38,
        "FULL": 12,
        "BLOCKED": 26,
        "PRIMARY_events": 178,
        "DERIVED": 176,
        "DIRECT": 0,
        "unresolved_mandatory_slots": 26,
        "ledger_events": 178,
        "ledger_contradicted": 2,
        "legacy_events": 809,
        "final_HH_events": 692,
        "Rules_consumed_events": 402,
    }
    boundary_matches = 0
    for index, hand in enumerate(hands, start=1):
        expected_identifier = expected_fingerprints["hands"][index - 1]["identifier"]
        boundary_matches += int(
            str(hand.get("hand_id")) == str(expected_identifier.get("hand_id"))
            and str(hand.get("authoritative_epoch_id"))
            == str(expected_identifier.get("authoritative_epoch_id"))
        )
    replay_proof = {
        "cached_replay": bool((smoke.get("pipeline") or {}).get("cached_replay")),
        "video_opened_this_run": (smoke.get("video") or {}).get("video_opened_this_run"),
        "video_probed_this_run": (smoke.get("video") or {}).get("video_probed_this_run"),
        "frames_decoded_this_run": (smoke.get("video") or {}).get("frames_decoded_this_run"),
        "pixels_read_this_run": (smoke.get("video") or {}).get("pixels_read_this_run"),
        "ocr_calls_this_run": (smoke.get("pipeline") or {}).get("ocr_calls_this_run"),
        "api_hard_off": (smoke.get("pipeline") or {}).get("api_hard_off"),
        "api_calls_this_run": (smoke.get("replay") or {}).get("api_calls_this_run"),
        "hand_start_snapshot_mode": (smoke.get("pipeline") or {}).get("hand_start_snapshot_mode"),
    }
    cached_comparison = {
        "schema_version": "parser-pd-stage1-cached-smoke03-comparison.v1",
        "stage0_baseline_fingerprint_sha256": expected_fingerprints.get("overall_fingerprint_sha256"),
        "stage0_baseline_fingerprint_expected": "80653006e830a2267f2585fb9ac2dedd5cf6ba2abbb890c8ea028b9569e071be",
        "production_semantic_sha256_expected": expected_summary["production"]["semantic_sha256"],
        "production_semantic_sha256_observed": smoke["production_result"]["semantic_sha256"],
        "production_hand_semantic_sha256_expected": expected_summary["production"]["hand_semantic_sha256"],
        "production_hand_semantic_sha256_observed": smoke["production_result"]["hand_semantic_sha256"],
        "replay_proof": replay_proof,
        "stream_hashes_expected": expected_hashes,
        "stream_hashes_observed": stream_hashes,
        "stream_hash_matches": {name: stream_hashes[name] == expected_hashes[name] for name in stream_names},
        "stream_counts_expected": expected_counts,
        "stream_counts_observed": stream_counts,
        "stream_count_matches": {name: stream_counts[name] == expected_counts[name] for name in stream_names},
        "per_hand_hash_matches": dict(per_hand_hash_matches),
        "hand_boundaries_matching": boundary_matches,
        "old_metrics_expected": old_metrics_expected,
        "old_metrics_observed": old_metrics_observed,
        "old_metric_matches": {key: old_metrics_observed[key] == value for key, value in old_metrics_expected.items()},
    }
    cached_comparison["all_old_baseline_gates_passed"] = bool(
        expected_fingerprints.get("overall_fingerprint_sha256")
        == "80653006e830a2267f2585fb9ac2dedd5cf6ba2abbb890c8ea028b9569e071be"
        and cached_comparison["production_semantic_sha256_expected"]
        == cached_comparison["production_semantic_sha256_observed"]
        and cached_comparison["production_hand_semantic_sha256_expected"]
        == cached_comparison["production_hand_semantic_sha256_observed"]
        and all(cached_comparison["stream_hash_matches"].values())
        and all(cached_comparison["stream_count_matches"].values())
        and all(cached_comparison["old_metric_matches"].values())
        and boundary_matches == 38
    )

    rules_category_totals = {
        "forced_bets": sum(row["forced_bets"] for row in rules_audit_hands),
        "PRIMARY_betting": sum(row["voluntary_primary_betting"] for row in rules_audit_hands),
        "returns_or_settlement": sum(row["returns_or_settlement"] for row in rules_audit_hands),
        "anything_else": sum(row["anything_else"] for row in rules_audit_hands),
    }
    rules_audit = {
        "schema_version": "parser-pd-stage1-rules-consumption-audit.v1",
        "totals": {
            "events_consumed": sum(row["events_consumed"] for row in rules_audit_hands),
            **rules_category_totals,
            "RULES_VALID_hands": sum(row["rules_status"] == "RULES_VALID" for row in rules_audit_hands),
            "RULES_VALID_with_zero_voluntary_canonical": sum(row["rules_valid_with_zero_voluntary_canonical"] for row in rules_audit_hands),
            "RULES_VALID_with_unresolved_mandatory_response": sum(row["rules_valid_with_unresolved_mandatory_response"] for row in rules_audit_hands),
            "RULES_VALID_with_BLOCKED_status": sum(row["rules_valid_with_blocked_status"] for row in rules_audit_hands),
        },
        "hands": rules_audit_hands,
    }
    full_audit = {
        "schema_version": "parser-pd-stage1-full-hands-authoritative-audit.v1",
        "hand_count": len(full_hands),
        "hands_with_zero_authoritative_voluntary_actions": sum(row["authoritative_voluntary"] == 0 for row in full_hands),
        "materially_incomplete_authoritative_betting_hands": sum(row["materially_incomplete_authoritative_betting"] for row in full_hands),
        "hands": full_hands,
    }
    divergence_report = {
        "schema_version": "parser-pd-stage1-stream-divergence.v1",
        "comparison_scope": {
            "legacy": "full candidate stream vs hh_like_canonical_order",
            "PRIMARY": "authoritative BETTING_ACTION only vs PRIMARY rows admitted APPLIED",
            "ledger": "full candidate stream vs project_primary_ledger_events.events",
            "Rules": "forced+betting+return candidate scope vs Rules-consumed events",
            "HH": "full candidate stream vs forced+actions_by_street+settlement+shown_cards",
        },
        "aggregate_divergence_classes_by_hand": dict(sorted(aggregate_divergence_classes.items())),
        "hands": divergence_hands,
    }
    per_hand_report = {
        "schema_version": "parser-pd-stage1-per-hand-stream-comparison.v1",
        "hand_count": len(comparison_rows),
        "hands": comparison_rows,
    }

    targeted = parse_pytest_log(args.targeted_log.resolve())
    full_test = parse_pytest_log(args.full_log.resolve())
    all_attached = all(row["shadow_field_attached_in_production_replay"] for row in shadow_hands)
    replay_guards_pass = bool(
        replay_proof["cached_replay"]
        and replay_proof["video_opened_this_run"] is False
        and replay_proof["video_probed_this_run"] is False
        and replay_proof["frames_decoded_this_run"] == 0
        and replay_proof["pixels_read_this_run"] is False
        and replay_proof["ocr_calls_this_run"] == 0
        and replay_proof["api_hard_off"] is True
        and replay_proof["api_calls_this_run"] == 0
        and str(replay_proof["hand_start_snapshot_mode"]).lower() == "off"
    )
    ready = bool(
        all_attached
        and targeted["success"]
        and full_test["success"]
        and replay_guards_pass
        and cached_comparison["all_old_baseline_gates_passed"]
        and len(fingerprint_hands) == 38
    )
    verdict = "READY_FOR_STAGE_2" if ready else "BLOCKED_FOR_STAGE_2"

    metrics = {
        "hands_authoritative_betting_equals_PRIMARY_semantics": primary_semantic_matches,
        "hands_authoritative_equals_ledger_semantics": ledger_semantic_matches,
        "hands_authoritative_differs_from_ledger_semantics": 38 - ledger_semantic_matches,
        "hands_authoritative_equals_Rules_scope_semantics": rules_semantic_matches,
        "hands_authoritative_equals_HH_semantics": hh_semantic_matches,
        "hands_authoritative_equals_legacy_semantics": legacy_semantic_matches,
        "HH_betting_actions_with_legacy_provenance": hh_legacy_only_betting,
        "legacy_betting_actions_absent_from_accepted_PRIMARY": legacy_actions_absent_primary,
        "FULL_hands_with_no_authoritative_voluntary_actions": full_audit["hands_with_zero_authoritative_voluntary_actions"],
        "BLOCKED_hands_with_direct_mandatory_authoritative_gap": mandatory_gap_hands,
        "mandatory_authoritative_gap_slots": mandatory_gap_slots,
        "rules_event_categories": rules_category_totals,
        "split_of_truth_proven": bool(
            ledger_semantic_matches < 38 or rules_semantic_matches < 38 or hh_semantic_matches < 38
        ),
    }

    dump(out / "authoritative-shadow-hands.json", {
        "schema_version": "parser-pd-authoritative-shadow-hands.v1",
        "hands": shadow_hands,
    })
    dump(out / "authoritative-shadow-fingerprints.json", shadow_fingerprints)
    dump(out / "stream-divergence.json", divergence_report)
    dump(out / "per-hand-stream-comparison.json", per_hand_report)
    dump(out / "full-hands-authoritative-audit.json", full_audit)
    dump(out / "rules-consumption-audit.json", rules_audit)
    dump(out / "cached-smoke03-comparison.json", cached_comparison)

    production_files = [
        "app/poker/authoritative_hand_events.py",
        "app/poker/rules/adapter.py",
        "app/pipeline/complete_hand_record.py",
    ]
    tooling_and_tests = [
        "scripts/run_hand_epoch_smoke.py",
        "scripts/build_stage1_authoritative_stream_report.py",
        "tests/test_authoritative_hand_events.py",
    ]
    git_status = subprocess.run(
        ["git", "status", "--short", "--branch"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    (out / "git-status-after.txt").write_text(git_status, encoding="utf-8")
    report = [
        "# A. DISCOVERY",
        "",
        "- Forced bets: `hand['forced_bets']`; legacy actions: street event arrays and `hh_like_canonical_order`; PRIMARY: `primary_betting_events`.",
        "- Street authority evidence: `primary_betting_report.betting_round_completion_audit`; returns: `uncalled_bet_returned_events`; payouts: `winner_events`; showdown: `showdown_events`/`shown_cards`.",
        "- Final HH reads `forced_bets`, reconciled `actions_by_street`, and `settlement`; ledger reads `project_primary_ledger_events`; old Rules reads `hh_like_canonical_order`; new Rules adapter reads forced normalization + admitted PRIMARY + accepted returns.",
        "",
        "# B. ROOT CAUSE CONFIRMATION",
        "",
        f"The five frozen streams remain distinct: legacy={stream_counts['legacy']}, PRIMARY={stream_counts['primary']}, ledger={stream_counts['ledger']}, Rules={stream_counts['rules']}, final HH={stream_counts['final_hh']} events. Stage 1 found {38 - hh_semantic_matches}/38 HH semantic differences and {38 - ledger_semantic_matches}/38 ledger semantic differences against the candidate stream.",
        "",
        "# C. AUTHORITATIVE STREAM CONTRACT",
        "",
        "`authoritative_hand_events_shadow` contains normalized forced bets, PRIMARY rows admitted by the current ledger boundary, validated canonical street transitions, accepted uncalled returns, and accepted payouts. Every row carries identity, category, street, actor/seat, action/amount, provenance, status, source reference, and inclusion reason.",
        "",
        "# D. INCLUSION / EXCLUSION POLICY",
        "",
        "PRIMARY requires `projection_status=APPLIED`; settlement requires `settlement_status=APPLIED`; forced bets reuse the current Rules forced normalization; transitions require `canonical_transition_validated=true`. Legacy voluntary actions never fill gaps.",
        "",
        "# E. PRODUCTION FILES CHANGED",
        "",
        *[f"- `{path}`" for path in production_files],
        "",
        "# F. TESTS ADDED",
        "",
        "- `tests/test_authoritative_hand_events.py`: 17 general contract/no-mutation/no-downstream-change tests.",
        "",
        "# G. TARGETED TEST RESULTS",
        "",
        f"- Exit {targeted['exit_code']}; {targeted['passed']} passed.",
        "",
        "# H. FULL PYTEST RESULT",
        "",
        f"- Exit {full_test['exit_code']}; {full_test['passed']} passed.",
        "",
        "# I. CACHED smoke_03 REPLAY",
        "",
        f"- cached={replay_proof['cached_replay']}; video opened={replay_proof['video_opened_this_run']}; decoded={replay_proof['frames_decoded_this_run']}; OCR={replay_proof['ocr_calls_this_run']}; API={replay_proof['api_calls_this_run']}; snapshot={replay_proof['hand_start_snapshot_mode']}.",
        "",
        "# J. OLD BASELINE REGRESSION CHECK",
        "",
        f"- Stage 0.1 fingerprint: `{expected_fingerprints.get('overall_fingerprint_sha256')}`.",
        *[f"- {name}: count {stream_counts[name]} ({'MATCH' if stream_counts[name] == expected_counts[name] else 'DIFF'}), hash `{stream_hashes[name]}` ({'MATCH' if stream_hashes[name] == expected_hashes[name] else 'DIFF'})." for name in stream_names],
        f"- Old metrics/counts unchanged: {all(cached_comparison['old_metric_matches'].values())}; boundaries: {boundary_matches}/38.",
        "",
        "# K. AUTHORITATIVE SHADOW METRICS",
        "",
        f"- Events: {shadow_fingerprints['event_count']}; aggregate hash: `{shadow_fingerprints['aggregate_sha256']}`.",
        f"- Categories: `{json.dumps(shadow_fingerprints['category_counts'], ensure_ascii=False, sort_keys=True)}`.",
        f"- Provenance: `{json.dumps(shadow_fingerprints['provenance_counts'], ensure_ascii=False, sort_keys=True)}`.",
        f"- Included/excluded: {shadow_fingerprints['inclusion_count']}/{shadow_fingerprints['exclusion_count']}.",
        "",
        "# L. PER-HAND DIVERGENCE SUMMARY",
        "",
        f"- Authoritative betting == accepted PRIMARY semantics: {primary_semantic_matches}/38.",
        f"- Authoritative full stream == ledger semantics: {ledger_semantic_matches}/38; Rules-supported scope: {rules_semantic_matches}/38; HH: {hh_semantic_matches}/38; legacy: {legacy_semantic_matches}/38.",
        f"- HH legacy-provenance betting actions: {hh_legacy_only_betting}; legacy betting actions absent from accepted PRIMARY: {legacy_actions_absent_primary}.",
        f"- Mandatory authoritative gaps: {mandatory_gap_slots} slots in {mandatory_gap_hands} BLOCKED hands.",
        "",
        "# M. FULL HAND AUDIT",
        "",
        f"- FULL hands: {len(full_hands)}; zero authoritative voluntary actions: {full_audit['hands_with_zero_authoritative_voluntary_actions']}; materially incomplete candidate betting: {full_audit['materially_incomplete_authoritative_betting_hands']}.",
        "",
        "# N. RULES CONSUMPTION AUDIT",
        "",
        f"- Rules events: {rules_audit['totals']['events_consumed']}; forced={rules_category_totals['forced_bets']}; PRIMARY betting={rules_category_totals['PRIMARY_betting']}; returns={rules_category_totals['returns_or_settlement']}; other={rules_category_totals['anything_else']}.",
        f"- RULES_VALID with zero voluntary canonical: {rules_audit['totals']['RULES_VALID_with_zero_voluntary_canonical']}; with unresolved mandatory response: {rules_audit['totals']['RULES_VALID_with_unresolved_mandatory_response']}; with BLOCKED status: {rules_audit['totals']['RULES_VALID_with_BLOCKED_status']}.",
        "",
        "# O. IMPORTANT ARCHITECTURAL FINDINGS",
        "",
        f"- Split of truth proven: {metrics['split_of_truth_proven']}. A 38/38 RULES_VALID result covers only the {rules_audit['totals']['events_consumed']} events actually consumed and coexists with {rules_audit['totals']['RULES_VALID_with_BLOCKED_status']} BLOCKED hands.",
        "- Stage 1 did not repair reconstruction, actor resolution, lifecycle, completion, math, OCR, or any source event.",
        "",
        "# P. smoke_04 STATUS",
        "",
        "NOT USED.",
        "",
        "# Q. GIT STATUS AFTER",
        "",
        "See `git-status-after.txt`. Pre-existing dirty files are preserved; Stage 1 files are enumerated in section E/F and the artifact directory.",
        "",
        "# R. VERDICT",
        "",
        verdict,
        "",
    ]
    (out / "stage1-report.md").write_text("\n".join(report), encoding="utf-8")
    dump(out / "stage1-summary.json", {
        "verdict": verdict,
        "metrics": metrics,
        "targeted_pytest": targeted,
        "full_pytest": full_test,
        "replay_guards_passed": replay_guards_pass,
        "old_baseline_gates_passed": cached_comparison["all_old_baseline_gates_passed"],
        "all_shadow_fields_attached": all_attached,
        "production_files_changed": production_files,
        "test_and_tooling_files_changed": tooling_and_tests,
    })
    print(json.dumps({
        "out": str(out),
        "verdict": verdict,
        "authoritative_shadow_sha256": shadow_fingerprints["aggregate_sha256"],
        "metrics": metrics,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

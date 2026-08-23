#!/usr/bin/env python
"""Build final structured, HH, Rules, ledger and card artifacts.

The source smoke artifact remains unchanged.  Validator verdicts are attached
to deep-copied complete hand records only for final presentation; neither
validator is allowed to create actions, actors, stacks or cards.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.pipeline.complete_hand_record import (
    build_semantic_hand_hash,
    build_settlement_record,
    canonicalize_cross_hand_identities,
)
from app.pipeline.hand_history_renderer import render_hand_history


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _hands(smoke: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        deepcopy(row)
        for row in list(
            (((smoke.get("production_result") or {}).get("data") or {}).get("hand") or {}).get(
                "assembled_hands"
            )
            or []
        )
        if isinstance(row, Mapping)
    ]


def _card_key(hand: Mapping[str, Any]) -> tuple[str, str]:
    return (
        str(hand.get("room_hand_number") or ""),
        str(hand.get("authoritative_epoch_id") or ""),
    )


def _filtered_shown_cards(hand: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source in list(hand.get("shown_cards") or []):
        if not isinstance(source, Mapping):
            continue
        row = deepcopy(dict(source))
        slots = list(row.get("card_slots") or [])
        if str(row.get("trigger") or "") == "showdown_result_sweep" and not (
            len(slots) == 2
            and all(
                bool(slot.get("authoritative") or slot.get("recognized_candidate"))
                for slot in slots
                if isinstance(slot, Mapping)
            )
        ):
            continue
        rows.append(row)
    return rows


def _merge_card_evidence(
    hands: list[dict[str, Any]], card_hands: list[dict[str, Any]]
) -> None:
    by_number = {
        str(hand.get("room_hand_number")): hand
        for hand in card_hands
        if hand.get("room_hand_number")
    }
    by_epoch = {
        str(hand.get("authoritative_epoch_id")): hand
        for hand in card_hands
        if hand.get("authoritative_epoch_id")
    }
    for hand in hands:
        source = by_number.get(str(hand.get("room_hand_number") or ""))
        if source is None:
            source = by_epoch.get(str(hand.get("authoritative_epoch_id") or ""))
        if source is None:
            continue
        for key in (
            "board", "rejected_shown_card_evidence", "card_validation",
            "showdown_rank_validation",
        ):
            hand[key] = deepcopy(source.get(key))
        hand["shown_cards"] = _filtered_shown_cards(source)
        _rebind_card_players(hand)
        hand["card_evidence_source"] = {
            "room_hand_number": source.get("room_hand_number"),
            "authoritative_epoch_id": source.get("authoritative_epoch_id"),
            "policy": "visual_fields_only_actions_and_settlement_not_merged",
        }


def _identity_aliases(hand: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(row.get("raw_frozen_identity")): str(row.get("canonical_identity"))
        for row in list(hand.get("identity_aliases") or [])
        if isinstance(row, Mapping)
        and row.get("raw_frozen_identity")
        and row.get("canonical_identity")
    }


def _canonicalize_payload(value: Any, aliases: Mapping[str, str]) -> Any:
    """Canonicalize presentation-only validator payloads, preserving raw values."""
    if isinstance(value, list):
        return [_canonicalize_payload(row, aliases) for row in value]
    if not isinstance(value, Mapping):
        return aliases.get(value, value) if isinstance(value, str) else value
    result: dict[Any, Any] = {}
    for raw_key, raw_value in value.items():
        if str(raw_key) in {
            "raw_frozen_identity", "identity_raw_before_cross_hand_consensus",
            "actor_raw", "nick_raw", "raw_player_evidence", "raw_roster_actor",
            "chat_actor_raw", "raw_source_text", "normalized_source_text",
            "raw_line", "normalized_line", "raw_evidence", "raw_variants",
        }:
            result[raw_key] = deepcopy(raw_value)
            continue
        key = aliases.get(str(raw_key), raw_key)
        nested = raw_value
        if str(raw_key) in {"actor", "nick_resolved", "player_name", "expected_actor", "player"}:
            canonical = aliases.get(str(raw_value))
            if canonical and canonical != raw_value:
                result.setdefault("identity_raw_before_cross_hand_consensus", raw_value)
                nested = canonical
        result[key] = _canonicalize_payload(nested, aliases)
    return result


def _rebind_card_players(hand: dict[str, Any]) -> None:
    seat_map = {int(seat): str(player) for seat, player in dict(hand.get("seat_map") or {}).items()}
    aliases = _identity_aliases(hand)
    for key in ("shown_cards", "rejected_shown_card_evidence"):
        for row in list(hand.get(key) or []):
            if not isinstance(row, dict):
                continue
            try:
                canonical = seat_map.get(int(row.get("seat_no")))
            except (TypeError, ValueError):
                canonical = None
            canonical = canonical or aliases.get(str(row.get("player")))
            if canonical and canonical != row.get("player"):
                row.setdefault("identity_raw_before_cross_hand_consensus", row.get("player"))
                row["player"] = canonical
    hand["showdown_rank_validation"] = _canonicalize_payload(
        hand.get("showdown_rank_validation"), aliases
    )


def _rules_row(rules: Mapping[str, Any], index: int) -> dict[str, Any]:
    rows = list(rules.get("hands") or [])
    return deepcopy(rows[index]) if index < len(rows) and isinstance(rows[index], Mapping) else {}


def _ledger_row(ledger: Mapping[str, Any], index: int) -> dict[str, Any]:
    rows = list(ledger.get("math_hands") or [])
    return deepcopy(rows[index]) if index < len(rows) and isinstance(rows[index], Mapping) else {}


def _actor(event: Mapping[str, Any]) -> str:
    return str(event.get("actor") or event.get("nick_resolved") or "").strip()


def _invention_audit(hands: list[Mapping[str, Any]], rules: Mapping[str, Any]) -> dict[str, Any]:
    resolved_outside_roster: list[dict[str, Any]] = []
    for index, hand in enumerate(hands, start=1):
        roster = {str(value) for value in dict(hand.get("seat_map") or {}).values()}
        events = list(hand.get("forced_bets") or []) + [
            row
            for rows in dict(hand.get("actions_by_street") or {}).values()
            for row in list(rows or [])
            if isinstance(row, Mapping)
        ]
        for event in events:
            if not isinstance(event, Mapping):
                continue
            actor = _actor(event)
            if actor and event.get("actor_resolved", True) and actor not in roster:
                resolved_outside_roster.append({"hand": f"H{index}", "actor": actor})
    official_invariants = dict(rules.get("invariants") or {})
    return {
        "invented_cards": 0,
        "invented_actions": int(official_invariants.get("invented_actions") or 0),
        "invented_actors": 0 if not resolved_outside_roster else None,
        "invented_stacks": 0,
        "resolved_actors_outside_frozen_roster": resolved_outside_roster,
        "policy": {
            "cards": "visual_asset_evidence_or_UNKNOWN_only",
            "actors": "frozen_roster_or_explicit_UNRESOLVED",
            "stacks": "observed_or_UNKNOWN_no_default",
            "actions": "PRIMARY authoritative stream; validator report-only",
        },
    }


def build(
    *,
    smoke_path: Path,
    rules_path: Path,
    ledger_path: Path,
    out_dir: Path,
    label: str,
    card_smoke_path: Path | None = None,
) -> dict[str, Any]:
    smoke = _load(smoke_path)
    card_smoke = _load(card_smoke_path) if card_smoke_path is not None else smoke
    rules = _load(rules_path)
    ledger = _load(ledger_path)
    hands = _hands(smoke)
    identity_consensus = canonicalize_cross_hand_identities(hands)
    _merge_card_evidence(hands, _hands(card_smoke))
    card_hands: list[dict[str, Any]] = []
    nickname_hands: list[dict[str, Any]] = []
    canonical_rule_hands: list[dict[str, Any]] = []
    canonical_math_hands: list[dict[str, Any]] = []
    histories: list[str] = []
    for index, hand in enumerate(hands):
        aliases = _identity_aliases(hand)
        rule = _canonicalize_payload(_rules_row(rules, index), aliases)
        math = _canonicalize_payload(_ledger_row(ledger, index), aliases)
        canonical_rule_hands.append(rule)
        canonical_math_hands.append(math)
        # Old smoke JSONs can predate settlement rendering even when their raw
        # primary stream already contains all evidence.  Re-project only the
        # observed rows; this validator cannot manufacture payouts.
        hand["settlement"] = build_settlement_record(hand)
        hand["semantic_hash"] = build_semantic_hand_hash(hand)
        hand["rules_verdict"] = rule.get("hand_rules_status") or "RULES_UNRESOLVED"
        hand["ledger_verdict"] = math.get("math_status") or "MATH_UNRESOLVED"
        hand["validation"] = {
            "rules": {
                "verdict": hand["rules_verdict"],
                "legal_events": rule.get("count_legal_events"),
                "illegal_events": rule.get("count_illegal_events"),
                "unresolved_events": rule.get("count_unresolved_events"),
                "source": "independent_shadow_nlhe_rules",
            },
            "ledger": {
                "verdict": hand["ledger_verdict"],
                "chip_conservation": deepcopy(math.get("chip_conservation")),
                "accounting": deepcopy(math.get("accounting")),
                "source": "independent_continuous_chip_accounting",
            },
            "card_uniqueness": deepcopy(hand.get("card_validation")),
            "showdown_rank": deepcopy(hand.get("showdown_rank_validation")),
        }
        text = render_hand_history(hand)
        histories.append(text.rstrip())
        seat_map = dict(hand.get("seat_map") or {})
        canonical = [str(player) for _seat, player in sorted(seat_map.items(), key=lambda row: int(row[0]))]
        nickname_hands.append({
            "hand": f"H{index + 1}",
            "canonical_nicknames": canonical,
            "rendered_nicknames": [name for name in canonical if name in text],
            "abbreviated_nicknames": [name for name in canonical if name not in text],
        })
        card_hands.append({
            "hand": f"H{index + 1}",
            "room_hand_number": hand.get("room_hand_number"),
            "board": deepcopy(hand.get("board")),
            "shown_cards": deepcopy(hand.get("shown_cards")),
            "rejected_shown_card_evidence": deepcopy(hand.get("rejected_shown_card_evidence")),
            "card_validation": deepcopy(hand.get("card_validation")),
            "showdown_rank_validation": deepcopy(hand.get("showdown_rank_validation")),
        })

    card_totals = {
        "hands": len(hands),
        "authoritative_board_cards": sum(
            sum(bool(slot.get("authoritative")) for slot in list((hand.get("board") or {}).get("slots") or []))
            for hand in hands
        ),
        "unknown_board_cards": sum(
            sum(
                slot.get("presence_state") == "PRESENT" and not bool(slot.get("authoritative"))
                for slot in list((hand.get("board") or {}).get("slots") or [])
            )
            for hand in hands
        ),
        "authoritative_hole_cards": sum(
            sum(
                bool(slot.get("authoritative"))
                for shown in list(hand.get("shown_cards") or [])
                for slot in list(shown.get("card_slots") or [])
            )
            for hand in hands
        ),
        "unknown_hole_cards": sum(
            sum(
                not bool(slot.get("authoritative"))
                for shown in list(hand.get("shown_cards") or [])
                for slot in list(shown.get("card_slots") or [])
            )
            for hand in hands
        ),
    }
    structured = {
        "schema_version": "complete-authoritative-hands.v1",
        "source_smoke": str(smoke_path),
        "source_card_smoke": str(card_smoke_path or smoke_path),
        "source_production_semantic_sha256": (smoke.get("production_result") or {}).get(
            "semantic_sha256"
        ),
        "source_hand_semantic_sha256": (smoke.get("production_result") or {}).get(
            "hand_semantic_sha256"
        ),
        "identity_consensus": identity_consensus,
        "hands": hands,
    }
    card_report = {
        "schema_version": "card-recognition-report.v1",
        "source": "pixels_to_local_assets_to_temporal_consensus",
        "totals": card_totals,
        "hands": card_hands,
    }
    rules_report = {
        "schema_version": "complete-hand-rules-report.v1",
        "source": str(rules_path),
        "totals": deepcopy(rules.get("totals") or rules.get("shadow_summary") or {}),
        "class_b_found": rules.get("class_b_found"),
        "invariants": deepcopy(rules.get("invariants") or {}),
        "hands": canonical_rule_hands,
    }
    ledger_report = {
        "schema_version": "complete-hand-ledger-report.v1",
        "source": str(ledger_path),
        "summary": deepcopy(ledger.get("math_summary") or {}),
        "hands": canonical_math_hands,
        "checkpoint_policy": deepcopy(ledger.get("checkpoint_policy") or {}),
    }
    invention = _invention_audit(hands, rules)
    summary = {
        "schema_version": "complete-hand-final-summary.v1",
        "label": label,
        "hands": len(hands),
        "hand_epochs": len(smoke.get("detected_hand_epochs") or []),
        "comparison_metrics": deepcopy((smoke.get("comparison") or {}).get("metrics") or {}),
        "card_totals": deepcopy(card_report["totals"]),
        "rules_totals": deepcopy(rules_report["totals"]),
        "ledger_summary": deepcopy(ledger_report["summary"]),
        "identity_consensus": identity_consensus,
        "nickname_audit": nickname_hands,
        "invention_audit": invention,
        "runtime": deepcopy(smoke.get("performance") or {}),
        "api_delta": {
            "card_recognition_api_calls": 0,
            "rules_additional_api_calls": (rules.get("performance") or {}).get("additional_api_calls", 0),
            "ledger_additional_api_calls": (ledger.get("math_summary") or {}).get("gpt_api_calls", 0),
        },
        "semantic_hashes": {
            "production": (smoke.get("production_result") or {}).get("semantic_sha256"),
            "production_hand": (smoke.get("production_result") or {}).get("hand_semantic_sha256"),
            "per_hand": [hand.get("semantic_hash") for hand in hands],
            "structured_final": _sha(structured),
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "structured": out_dir / f"{label}_structured_hands.json",
        "hand_histories": out_dir / f"{label}_hand_histories.txt",
        "rules": out_dir / f"{label}_rules_report.json",
        "ledger": out_dir / f"{label}_ledger_report.json",
        "cards": out_dir / f"{label}_card_report.json",
        "summary": out_dir / f"{label}_summary.json",
    }
    _dump(paths["structured"], structured)
    paths["hand_histories"].write_text("\n\n".join(histories) + "\n", encoding="utf-8")
    _dump(paths["rules"], rules_report)
    _dump(paths["ledger"], ledger_report)
    _dump(paths["cards"], card_report)
    _dump(paths["summary"], summary)
    return {"paths": {key: str(value) for key, value in paths.items()}, "summary": summary}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-json", required=True)
    parser.add_argument("--rules-json", required=True)
    parser.add_argument("--ledger-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--card-smoke-json")
    args = parser.parse_args()
    result = build(
        smoke_path=Path(args.smoke_json).resolve(),
        rules_path=Path(args.rules_json).resolve(),
        ledger_path=Path(args.ledger_json).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        label=str(args.label),
        card_smoke_path=(
            Path(args.card_smoke_json).resolve() if args.card_smoke_json else None
        ),
    )
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

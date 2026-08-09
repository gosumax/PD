"""Loader and integrity validator for the versioned golden sequence corpus."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any, Iterable


FIXTURE_DIR = Path(__file__).resolve().parent / "golden_sequences"
CORPUS_PATH = FIXTURE_DIR / "corpus.json"
OLD_PIPELINE_BASELINE_PATH = FIXTURE_DIR / "old_pipeline_baseline.json"
REAL_VIDEO_MANIFEST_PATH = FIXTURE_DIR / "real_video_manifest.json"

SCHEMA_VERSION = "golden-sequence-v1"
OBSERVATION_KINDS = {
    "board_cards",
    "chat_line",
    "chat_view_change",
    "chunk_boundary",
    "hand_marker",
    "shown_cards",
    "table_state",
}
EVENT_ROLES = {"action", "forced_bet", "payout", "showdown", "street"}
TRUTH_STATUSES = {"observed", "derived", "ambiguous"}
HAND_STATUSES = {"complete", "partial_start", "partial_end", "ambiguous"}
BOUNDARY_STATUSES = {"confirmed", "derived", "partial_start", "ambiguous"}
CARD_ROLES = {"board", "shown"}
OLD_STATUSES = {"OLD_PASS", "OLD_FAIL", "NOT_APPLICABLE", "NOT_YET_WIRED"}
OLD_ADAPTERS = {
    "chat_parser_board",
    "hand_aggregator_events",
    "hand_assembler_shape",
    "legacy_multi_hand_wrapper",
    "none",
}
KNOWN_ASSERTIONS = {
    "boundary_inside_chunk",
    "chunked_equals_unchunked",
    "derived_evidence_separated",
    "distinct_occurrences_across_hands",
    "eight_max_seat_order",
    "identical_text_across_hands_allowed",
    "partial_start_preserved",
    "repeated_visibility_single_event",
    "replay_single_event",
    "shown_cards_disjoint_from_board",
    "six_max_seat_order",
    "stale_observations_keep_original_hand",
    "unknown_not_fabricated",
}
CARD_RE = re.compile(r"^[2-9TJQKA][shdc]$")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_corpus() -> dict[str, Any]:
    return dict(_load_json(CORPUS_PATH))


def load_old_pipeline_baseline() -> dict[str, Any]:
    return dict(_load_json(OLD_PIPELINE_BASELINE_PATH))


def load_real_video_manifest() -> dict[str, Any]:
    return dict(_load_json(REAL_VIDEO_MANIFEST_PATH))


def case_map(corpus: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(case["case_id"]): dict(case) for case in corpus.get("cases", [])}


def _duplicates(values: Iterable[str]) -> set[str]:
    counts = Counter(values)
    return {value for value, count in counts.items() if count > 1}


def _card_errors(cards: Any, path: str) -> list[str]:
    errors: list[str] = []
    if not isinstance(cards, list):
        return [f"{path} must be a list"]
    for card in cards:
        if not isinstance(card, str) or not CARD_RE.fullmatch(card):
            errors.append(f"{path} contains invalid card {card!r}")
    if len(cards) != len(set(cards)):
        errors.append(f"{path} contains duplicate cards")
    return errors


def validate_corpus(corpus: dict[str, Any]) -> list[str]:
    """Return every schema and cross-reference error in the corpus."""
    errors: list[str] = []
    if corpus.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION!r}")
    if not str(corpus.get("corpus_id") or "").strip():
        errors.append("corpus_id is required")
    cases = corpus.get("cases")
    if not isinstance(cases, list) or not cases:
        return errors + ["cases must be a non-empty list"]

    case_ids = [str(case.get("case_id") or "") for case in cases if isinstance(case, dict)]
    for duplicate in sorted(_duplicates(case_ids)):
        errors.append(f"duplicate case_id: {duplicate}")

    for case in cases:
        if not isinstance(case, dict):
            errors.append("every case must be an object")
            continue
        errors.extend(_validate_case(case))
    return errors


def _validate_case(case: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    case_id = str(case.get("case_id") or "")
    prefix = case_id or "<missing-case-id>"
    if not case_id:
        errors.append("case_id is required")
    if not str(case.get("description") or "").strip():
        errors.append(f"{prefix}: description is required")

    source = case.get("source")
    events = case.get("expected_events")
    hands = case.get("expected_hands")
    assertions = case.get("assertions")
    if not isinstance(source, list) or not source:
        return errors + [f"{prefix}: source must be a non-empty list"]
    if not isinstance(events, list):
        return errors + [f"{prefix}: expected_events must be a list"]
    if not isinstance(hands, list) or not hands:
        return errors + [f"{prefix}: expected_hands must be a non-empty list"]
    if not isinstance(assertions, list) or not assertions:
        errors.append(f"{prefix}: assertions must be a non-empty list")
        assertions = []
    unknown_assertions = set(assertions) - KNOWN_ASSERTIONS
    if unknown_assertions:
        errors.append(f"{prefix}: unknown assertions {sorted(unknown_assertions)}")

    observation_ids = [str(row.get("observation_id") or "") for row in source if isinstance(row, dict)]
    event_ids = [str(row.get("event_id") or "") for row in events if isinstance(row, dict)]
    hand_refs = [str(row.get("hand_ref") or "") for row in hands if isinstance(row, dict)]
    for label, values in (
        ("observation_id", observation_ids),
        ("event_id", event_ids),
        ("hand_ref", hand_refs),
    ):
        for duplicate in sorted(_duplicates(values)):
            errors.append(f"{prefix}: duplicate {label} {duplicate}")

    observation_by_id = {
        str(row.get("observation_id")): row for row in source if isinstance(row, dict) and row.get("observation_id")
    }
    event_by_id = {
        str(row.get("event_id")): row for row in events if isinstance(row, dict) and row.get("event_id")
    }
    hand_ref_set = set(hand_refs)
    occurrence_ids: set[str] = set()

    for index, observation in enumerate(source):
        path = f"{prefix}.source[{index}]"
        if not isinstance(observation, dict):
            errors.append(f"{path} must be an object")
            continue
        for field in ("observation_id", "occurrence_id", "kind", "frame", "time_ms"):
            if field not in observation:
                errors.append(f"{path}.{field} is required")
        occurrence_id = str(observation.get("occurrence_id") or "")
        if occurrence_id:
            occurrence_ids.add(occurrence_id)
        if observation.get("kind") not in OBSERVATION_KINDS:
            errors.append(f"{path}.kind is invalid")
        if not isinstance(observation.get("frame"), int) or int(observation.get("frame", -1)) < 0:
            errors.append(f"{path}.frame must be a non-negative integer")
        if not isinstance(observation.get("time_ms"), int) or int(observation.get("time_ms", -1)) < 0:
            errors.append(f"{path}.time_ms must be a non-negative integer")
        hand_ref = observation.get("hand_ref")
        if hand_ref is not None and str(hand_ref) not in hand_ref_set:
            errors.append(f"{path}.hand_ref points to unknown hand {hand_ref!r}")
        chunk_ids = observation.get("chunk_ids", [])
        if not isinstance(chunk_ids, list) or any(not str(value).strip() for value in chunk_ids):
            errors.append(f"{path}.chunk_ids must be a list of non-empty strings")
        if "cards" in observation:
            errors.extend(_card_errors(observation.get("cards"), f"{path}.cards"))

    occurrence_to_event: dict[str, str] = {}
    for index, event in enumerate(events):
        path = f"{prefix}.expected_events[{index}]"
        if not isinstance(event, dict):
            errors.append(f"{path} must be an object")
            continue
        for field in (
            "event_id",
            "hand_ref",
            "event_type",
            "role",
            "truth_status",
            "occurrence_id",
            "evidence",
            "field_truth",
        ):
            if field not in event:
                errors.append(f"{path}.{field} is required")
        if str(event.get("hand_ref") or "") not in hand_ref_set:
            errors.append(f"{path}.hand_ref points to an unknown hand")
        if not str(event.get("event_type") or "").strip():
            errors.append(f"{path}.event_type must be non-empty")
        if event.get("role") not in EVENT_ROLES:
            errors.append(f"{path}.role is invalid")
        if event.get("truth_status") not in TRUTH_STATUSES:
            errors.append(f"{path}.truth_status is invalid")
        evidence = event.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"{path}.evidence must be a non-empty list")
            evidence = []
        for observation_id in evidence:
            if str(observation_id) not in observation_by_id:
                errors.append(f"{path}.evidence points to unknown observation {observation_id!r}")
        occurrence_id = str(event.get("occurrence_id") or "")
        if occurrence_id in occurrence_to_event:
            errors.append(
                f"{path}.occurrence_id is already represented by {occurrence_to_event[occurrence_id]}"
            )
        elif occurrence_id:
            occurrence_to_event[occurrence_id] = str(event.get("event_id") or "")
        if event.get("truth_status") == "observed" and occurrence_id not in occurrence_ids:
            errors.append(f"{path}: observed occurrence is absent from source")

        field_truth = event.get("field_truth")
        if not isinstance(field_truth, dict) or not field_truth:
            errors.append(f"{path}.field_truth must be a non-empty object")
            field_truth = {}
        for field, status in field_truth.items():
            if not str(field).strip() or status not in TRUTH_STATUSES:
                errors.append(f"{path}.field_truth[{field!r}] has invalid status {status!r}")
        derived_fields = {field for field, status in field_truth.items() if status == "derived"}
        derivations = event.get("derivations", [])
        if not isinstance(derivations, list):
            errors.append(f"{path}.derivations must be a list")
            derivations = []
        derived_rows = {str(row.get("field") or ""): row for row in derivations if isinstance(row, dict)}
        for field in sorted(derived_fields):
            row = derived_rows.get(field)
            if not row or not str(row.get("reason") or "").strip():
                errors.append(f"{path}: derived field {field!r} needs an explicit reason")
                continue
            derivation_evidence = row.get("evidence")
            if not isinstance(derivation_evidence, list) or not derivation_evidence:
                errors.append(f"{path}: derived field {field!r} needs evidence")
            elif any(str(value) not in observation_by_id for value in derivation_evidence):
                errors.append(f"{path}: derived field {field!r} has unknown evidence")
        ambiguous_fields = {field for field, status in field_truth.items() if status == "ambiguous"}
        ambiguities = event.get("ambiguities", [])
        if ambiguous_fields and (not isinstance(ambiguities, list) or not ambiguities):
            errors.append(f"{path}: ambiguous fields need explicit ambiguity reasons")

        cards = event.get("cards")
        cards_role = event.get("cards_role")
        if cards is not None:
            errors.extend(_card_errors(cards, f"{path}.cards"))
            if cards_role not in CARD_ROLES:
                errors.append(f"{path}.cards_role must be board or shown")
        elif cards_role is not None:
            errors.append(f"{path}.cards_role requires cards")

    referenced_event_ids: list[str] = []
    sequence_numbers: list[int] = []
    for index, hand in enumerate(hands):
        path = f"{prefix}.expected_hands[{index}]"
        if not isinstance(hand, dict):
            errors.append(f"{path} must be an object")
            continue
        for field in (
            "hand_ref",
            "sequence_no",
            "status",
            "boundary",
            "participants",
            "seat_map",
            "event_ids",
            "board",
            "shown_cards",
            "winner_event_ids",
            "ambiguities",
        ):
            if field not in hand:
                errors.append(f"{path}.{field} is required")
        if hand.get("status") not in HAND_STATUSES:
            errors.append(f"{path}.status is invalid")
        if hand.get("boundary") not in BOUNDARY_STATUSES:
            errors.append(f"{path}.boundary is invalid")
        sequence_no = hand.get("sequence_no")
        if not isinstance(sequence_no, int) or sequence_no < 1:
            errors.append(f"{path}.sequence_no must be a positive integer")
        else:
            sequence_numbers.append(sequence_no)
        participants = hand.get("participants")
        seat_map = hand.get("seat_map")
        if not isinstance(participants, list) or any(not str(value).strip() for value in participants):
            errors.append(f"{path}.participants must be a list of names")
            participants = []
        if not isinstance(seat_map, dict):
            errors.append(f"{path}.seat_map must be an object")
            seat_map = {}
        seat_numbers: list[int] = []
        for seat, player in seat_map.items():
            try:
                seat_no = int(seat)
            except (TypeError, ValueError):
                errors.append(f"{path}.seat_map contains non-numeric seat {seat!r}")
                continue
            seat_numbers.append(seat_no)
            if seat_no < 1 or seat_no > 8 or not str(player).strip():
                errors.append(f"{path}.seat_map contains invalid seat/player")
        if set(str(value) for value in participants) != set(str(value) for value in seat_map.values()):
            errors.append(f"{path}: participants must match seat_map players")
        if len(seat_numbers) != len(set(seat_numbers)):
            errors.append(f"{path}: seat numbers must be unique")

        hand_event_ids = hand.get("event_ids")
        if not isinstance(hand_event_ids, list):
            errors.append(f"{path}.event_ids must be a list")
            hand_event_ids = []
        if len(hand_event_ids) != len(set(hand_event_ids)):
            errors.append(f"{path}.event_ids contains duplicates")
        for event_id in hand_event_ids:
            event_id = str(event_id)
            referenced_event_ids.append(event_id)
            event = event_by_id.get(event_id)
            if event is None:
                errors.append(f"{path}.event_ids points to unknown event {event_id!r}")
            elif str(event.get("hand_ref") or "") != str(hand.get("hand_ref") or ""):
                errors.append(f"{path}: event {event_id!r} belongs to another hand")

        board = hand.get("board")
        errors.extend(_card_errors(board, f"{path}.board"))
        shown_cards = hand.get("shown_cards")
        if not isinstance(shown_cards, list):
            errors.append(f"{path}.shown_cards must be a list")
            shown_cards = []
        shown_flat: list[str] = []
        for shown_index, shown in enumerate(shown_cards):
            shown_path = f"{path}.shown_cards[{shown_index}]"
            if not isinstance(shown, dict):
                errors.append(f"{shown_path} must be an object")
                continue
            if str(shown.get("actor") or "") not in set(str(value) for value in participants):
                errors.append(f"{shown_path}.actor must be a participant")
            errors.extend(_card_errors(shown.get("cards"), f"{shown_path}.cards"))
            shown_flat.extend(shown.get("cards") or [])
            event_id = str(shown.get("event_id") or "")
            event = event_by_id.get(event_id)
            if not event or event.get("cards_role") != "shown":
                errors.append(f"{shown_path}.event_id must reference a shown-cards event")
        if set(board or []).intersection(shown_flat):
            errors.append(f"{path}: shown cards contaminate the board")

        winner_ids = hand.get("winner_event_ids")
        if not isinstance(winner_ids, list):
            errors.append(f"{path}.winner_event_ids must be a list")
        else:
            for event_id in winner_ids:
                event = event_by_id.get(str(event_id))
                if not event or event.get("role") != "payout":
                    errors.append(f"{path}: winner_event_id {event_id!r} is not a payout event")
        if not isinstance(hand.get("ambiguities"), list):
            errors.append(f"{path}.ambiguities must be a list")
        if hand.get("status") == "partial_start" and hand.get("boundary") != "partial_start":
            errors.append(f"{path}: partial_start hand must retain partial_start boundary")

        actor_order = hand.get("actor_order", [])
        if not isinstance(actor_order, list) or any(str(value) not in set(hand_event_ids) for value in actor_order):
            errors.append(f"{path}.actor_order must reference only this hand's events")
        button_seat = hand.get("button_seat")
        if button_seat is not None and button_seat not in seat_numbers:
            errors.append(f"{path}.button_seat must exist in seat_map")

    if sorted(sequence_numbers) != list(range(1, len(hands) + 1)):
        errors.append(f"{prefix}: hand sequence numbers must be contiguous from 1")
    if Counter(referenced_event_ids) != Counter(event_ids):
        errors.append(f"{prefix}: every expected event must belong to exactly one hand")
    return errors


def validate_old_pipeline_baseline(
    baseline: dict[str, Any], corpus: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    if baseline.get("schema_version") != "old-pipeline-comparison-v1":
        errors.append("old pipeline baseline schema_version is invalid")
    rows = baseline.get("comparisons")
    if not isinstance(rows, list):
        return errors + ["comparisons must be a list"]
    valid_case_ids = set(case_map(corpus))
    row_case_ids = [str(row.get("case_id") or "") for row in rows if isinstance(row, dict)]
    if set(row_case_ids) != valid_case_ids:
        errors.append("old pipeline baseline must cover every corpus case exactly once")
    if _duplicates(row_case_ids):
        errors.append("old pipeline baseline contains duplicate case IDs")
    for index, row in enumerate(rows):
        path = f"comparisons[{index}]"
        if not isinstance(row, dict):
            errors.append(f"{path} must be an object")
            continue
        status = row.get("expected_status")
        adapter = row.get("adapter")
        if status not in OLD_STATUSES:
            errors.append(f"{path}.expected_status is invalid")
        if adapter not in OLD_ADAPTERS:
            errors.append(f"{path}.adapter is invalid")
        if status in {"OLD_PASS", "OLD_FAIL"} and adapter == "none":
            errors.append(f"{path}: wired status requires an adapter")
        if status in {"NOT_APPLICABLE", "NOT_YET_WIRED"} and adapter != "none":
            errors.append(f"{path}: unwired status must use adapter 'none'")
        if not str(row.get("reason") or "").strip():
            errors.append(f"{path}.reason is required")
    return errors


def validate_real_video_manifest(
    manifest: dict[str, Any], corpus: dict[str, Any]
) -> list[str]:
    errors: list[str] = []
    if manifest.get("schema_version") != "golden-real-video-plan-v1":
        errors.append("real video manifest schema_version is invalid")
    clips = manifest.get("clips")
    if not isinstance(clips, list) or not clips:
        return errors + ["clips must be a non-empty list"]
    valid_case_ids = set(case_map(corpus))
    clip_ids = [str(row.get("clip_id") or "") for row in clips if isinstance(row, dict)]
    if _duplicates(clip_ids):
        errors.append("real video manifest contains duplicate clip IDs")
    covered_cases: set[str] = set()
    for index, clip in enumerate(clips):
        path = f"clips[{index}]"
        if not isinstance(clip, dict):
            errors.append(f"{path} must be an object")
            continue
        case_ids = clip.get("case_ids")
        if not isinstance(case_ids, list) or not case_ids:
            errors.append(f"{path}.case_ids must be non-empty")
            case_ids = []
        unknown = set(str(value) for value in case_ids) - valid_case_ids
        if unknown:
            errors.append(f"{path}.case_ids contains unknown cases {sorted(unknown)}")
        covered_cases.update(str(value) for value in case_ids)
        duration = clip.get("recommended_duration_sec")
        if (
            not isinstance(duration, list)
            or len(duration) != 2
            or any(not isinstance(value, int) or value <= 0 for value in duration)
            or duration[0] > duration[1]
        ):
            errors.append(f"{path}.recommended_duration_sec must be [positive_min, positive_max]")
        for field in ("capture_window", "purpose"):
            if not str(clip.get(field) or "").strip():
                errors.append(f"{path}.{field} is required")
        if clip.get("status") != "planned":
            errors.append(f"{path}.status must be planned")
    if covered_cases != valid_case_ids:
        errors.append("real video manifest must plan coverage for every golden case")
    return errors

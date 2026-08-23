from __future__ import annotations

from app.poker.rules.stage7_integration import compare_semantic_event_streams


def _row(
    *,
    event_id: str,
    actor: str = "alice",
    seat: int = 2,
    action: str = "CALL",
    incremental: int | None = 100,
    raise_to: int | None = None,
    total: int | None = 100,
    rules_amount: int | None = 100,
    provenance: str = "LEGACY_OBSERVED",
    admission: str = "OLD_HH_CANONICAL_ORDER",
) -> dict:
    return {
        "event_id": event_id,
        "category": "BETTING_ACTION",
        "event_type": action.lower(),
        "street": "preflop",
        "actor": actor,
        "actor_seat": seat,
        "semantic_action": action,
        "incremental_amount": incremental,
        "raise_to": raise_to,
        "total_street_contribution": total,
        "rules_amount": rules_amount,
        "provenance": provenance,
        "admission_status": admission,
    }


def _new_metadata(row: dict) -> dict:
    return {
        **row,
        "event_id": str(row["event_id"]).replace("legacy:", "primary:"),
        "provenance": "PRIMARY_DIRECT",
        "admission_status": "APPLIED",
    }


def test_trace_metadata_does_not_create_semantic_divergence() -> None:
    old = _row(event_id="legacy:call")
    new = _new_metadata(old)

    comparison = compare_semantic_event_streams([old], [new])

    assert comparison["semantic_equal"] is True
    assert comparison["root_cause_class"] == "NONE"
    assert comparison["trace_metadata"]["trace_equal"] is False


def test_different_actor_seat_is_actor_difference() -> None:
    old = _row(event_id="legacy:call", seat=2)
    new = _new_metadata({**old, "actor_seat": 3})

    comparison = compare_semantic_event_streams([old], [new])

    assert comparison["root_cause_class"] == "ACTOR_DIFFERENCE"


def test_call_vs_fold_is_action_semantic_difference() -> None:
    old = _row(event_id="legacy:call", action="CALL")
    new = _new_metadata(
        {
            **old,
            "semantic_action": "FOLD",
            "event_type": "folds",
            "incremental_amount": 0,
            "rules_amount": 0,
            "total_street_contribution": 0,
        }
    )

    comparison = compare_semantic_event_streams([old], [new])

    assert comparison["root_cause_class"] == "ACTION_SEMANTIC_DIFFERENCE"


def test_same_raise_to_ignores_incremental_representation_and_trace() -> None:
    old = _row(
        event_id="legacy:raise",
        action="RAISE_TO",
        incremental=None,
        raise_to=300,
        total=300,
        rules_amount=300,
    )
    new = _new_metadata({**old, "incremental_amount": 200})

    comparison = compare_semantic_event_streams([old], [new])

    assert comparison["semantic_equal"] is True
    assert comparison["root_cause_class"] == "NONE"
    assert comparison["trace_metadata"]["trace_equal"] is False


def test_different_raise_to_target_is_amount_semantic_difference() -> None:
    old = _row(
        event_id="legacy:raise",
        action="RAISE_TO",
        incremental=None,
        raise_to=300,
        total=300,
        rules_amount=300,
    )
    new = _new_metadata(
        {
            **old,
            "incremental_amount": 300,
            "raise_to": 400,
            "total_street_contribution": 400,
            "rules_amount": 300,
        }
    )

    comparison = compare_semantic_event_streams([old], [new])

    assert comparison["root_cause_class"] == "AMOUNT_SEMANTIC_DIFFERENCE"


def test_extra_old_semantic_action_is_missing_in_new() -> None:
    call = _row(event_id="legacy:call")
    fold = _row(
        event_id="legacy:fold",
        actor="bob",
        seat=3,
        action="FOLD",
        incremental=0,
        total=0,
        rules_amount=0,
    )

    comparison = compare_semantic_event_streams([call, fold], [_new_metadata(call)])

    assert comparison["root_cause_class"] == "EVENT_MISSING_IN_NEW"
    assert comparison["old_row"]["event_id"] == "legacy:fold"
    assert comparison["new_row"] is None


def test_extra_new_semantic_action_is_missing_in_old() -> None:
    call = _row(event_id="legacy:call")
    fold = _new_metadata(
        _row(
            event_id="legacy:fold",
            actor="bob",
            seat=3,
            action="FOLD",
            incremental=0,
            total=0,
            rules_amount=0,
        )
    )

    comparison = compare_semantic_event_streams([call], [_new_metadata(call), fold])

    assert comparison["root_cause_class"] == "EVENT_MISSING_IN_OLD"
    assert comparison["old_row"] is None
    assert comparison["new_row"]["event_id"] == "primary:fold"


def test_whole_stream_can_have_semantic_parity_and_trace_difference() -> None:
    old = [
        _row(event_id="legacy:call"),
        _row(
            event_id="legacy:fold",
            actor="bob",
            seat=3,
            action="FOLD",
            incremental=0,
            total=0,
            rules_amount=0,
        ),
    ]
    new = [_new_metadata(row) for row in old]

    comparison = compare_semantic_event_streams(old, new)

    assert comparison["semantic_equal"] is True
    assert comparison["trace_metadata"]["trace_equal"] is False
    assert comparison["trace_metadata"]["metadata_only_difference_count"] == 2


def test_context_dependent_all_in_amount_is_not_force_matched() -> None:
    old = _row(
        event_id="legacy:all-in",
        action="ALL_IN",
        incremental=None,
        total=None,
        rules_amount=500,
    )
    new = _new_metadata(old)

    comparison = compare_semantic_event_streams([old], [new])

    assert comparison["semantic_equal"] is False
    assert comparison["semantic_comparison_resolved"] is False
    assert comparison["root_cause_class"] == "AMOUNT_SEMANTICS_UNRESOLVED"


def test_call_compares_increment_not_total_street_representation() -> None:
    old = _row(event_id="legacy:call", incremental=100, total=None)
    new = _new_metadata({**old, "total_street_contribution": 300})

    comparison = compare_semantic_event_streams([old], [new])

    assert comparison["semantic_equal"] is True
    assert comparison["root_cause_class"] == "NONE"


def test_swapped_semantic_events_are_order_difference() -> None:
    first = _row(event_id="legacy:first", actor="alice", seat=2)
    second = _row(event_id="legacy:second", actor="bob", seat=3)

    comparison = compare_semantic_event_streams(
        [first, second],
        [_new_metadata(second), _new_metadata(first)],
    )

    assert comparison["root_cause_class"] == "ORDER_DIFFERENCE"


def test_non_rules_legacy_markers_do_not_shift_semantic_alignment() -> None:
    call = _row(event_id="legacy:call")
    marker = {
        **_row(event_id="legacy:flop", action="STREET_FLOP"),
        "category": "STREET_TRANSITION",
        "street": "flop",
    }

    comparison = compare_semantic_event_streams(
        [marker, call],
        [_new_metadata(call)],
    )

    assert comparison["semantic_equal"] is True
    assert comparison["alignment"]["events_ignored_outside_overlap_old"] == 1

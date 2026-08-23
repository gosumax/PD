from scripts.build_full_hand_completion_audit import (
    _best_known_contradictions,
    _comparison_signature,
    _mandatory_slot_diagnostic,
    _slot_diagnostics_markdown,
)


def test_best_known_comparison_does_not_protect_already_contradicted_action():
    evidence = [
        {
            "semantic_action": "RAISE_TO",
            "chat_hint": {
                "status": "CONTRADICTION",
                "event_type": "folds",
                "amount": None,
                "source": {"source_frame_index": 780},
            },
        }
    ]

    contradictions = _best_known_contradictions(evidence)

    assert contradictions == [
        {
            "type": "PREEXISTING_SOURCE_CONTRADICTION",
            "event_type": "folds",
            "amount": None,
            "source": {"source_frame_index": 780},
        }
    ]


def test_best_known_comparison_still_protects_uncontradicted_action():
    assert _best_known_contradictions(
        [{"semantic_action": "CALL", "chat_hint": {"status": "CONFIRMATION"}}]
    ) == []


def test_best_known_comparison_uses_frozen_seat_across_nickname_refinement():
    old = {
        "street": "preflop",
        "actor": "truncated_nick",
        "actor_seat": 6,
        "semantic_action": "FOLD",
    }
    new = {
        "street": "preflop",
        "actor": "canonical_full_nickname",
        "actor_seat": 6,
        "semantic_action": "FOLD",
    }

    assert _comparison_signature(old) == _comparison_signature(new)


def test_legacy_event_type_and_primary_semantic_share_one_action_signature():
    legacy = {
        "street": "preflop",
        "actor": "A",
        "actor_seat": 1,
        "event_type": "raises_to",
        "amount": 300,
    }
    primary = {
        "street": "preflop",
        "actor": "A",
        "actor_seat": 1,
        "semantic_action": "RAISE_TO",
        "incremental_amount": 300,
        "total_street_contribution": 300,
    }

    assert _comparison_signature(legacy) == _comparison_signature(primary)


def test_mandatory_slot_diagnostic_explains_legal_and_excluded_classes():
    slot = {
        "hand_id": "hand-1",
        "street": "turn",
        "actor": "B",
        "seat": 2,
        "action_order_index": 4,
        "actor_contribution": 100,
        "current_bet": 150,
        "amount_to_call": 50,
        "actor_remaining_stack": 900,
        "last_full_raise": 100,
        "reopening_state": {"reopen_blocked": True},
        "pending_responders_before": ["B", "A"],
        "legal_action_hypotheses": [
            {"semantic_action": "FOLD", "sizing_status": "NOT_APPLICABLE"},
            {"semantic_action": "CALL", "amount": 50, "sizing_status": "EXACT"},
        ],
        "excluded_action_classes": [
            {
                "semantic_action": "RAISE_TO",
                "reason_code": "SHORT_ALL_IN_DID_NOT_REOPEN_RAISE",
                "reason": "Actor already acted.",
            }
        ],
        "blocker": True,
    }

    diagnostic = _mandatory_slot_diagnostic("H1", slot)

    assert diagnostic == {
        "hand": "H1",
        "hand_id": "hand-1",
        "street": "turn",
        "action_order_index": 4,
        "expected_actor": "B",
        "seat": 2,
        "actor_contribution": 100,
        "current_target": 150,
        "amount_owed": 50,
        "stack_remaining": 900,
        "last_full_raise": 100,
        "reopening_blocked": True,
        "pending_responders": ["B", "A"],
        "legal_action_classes": ["FOLD", "CALL"],
        "legal_sizing_domains": slot["legal_action_hypotheses"],
        "excluded_action_classes": slot["excluded_action_classes"],
        "state_source": "state_before_slot",
        "evidence_independent": True,
        "blocker": True,
        "final_resolution": {},
    }


def test_mandatory_slot_markdown_contains_distribution_and_exclusion_reason():
    audit = {
        "source_smoke": "cached.json",
        "summary": {
            "legal_hypothesis_distribution": {
                "zero": 0,
                "exactly_one": 0,
                "multiple": 1,
            }
        },
        "mandatory_slot_diagnostics": [
            {
                "hand": "H1",
                "street": "turn",
                "action_order_index": 4,
                "expected_actor": "B",
                "seat": 2,
                "actor_contribution": 100,
                "current_target": 150,
                "amount_owed": 50,
                "stack_remaining": 900,
                "last_full_raise": 100,
                "reopening_blocked": True,
                "pending_responders": ["B", "A"],
                "legal_action_classes": ["FOLD", "CALL"],
                "excluded_action_classes": [
                    {
                        "semantic_action": "RAISE_TO",
                        "reason_code": "SHORT_ALL_IN_DID_NOT_REOPEN_RAISE",
                    }
                ],
            }
        ],
    }

    markdown = _slot_diagnostics_markdown(audit)

    assert "zero=0, exactly_one=0, multiple=1" in markdown
    assert "pending order: ['B', 'A']" in markdown
    assert "RAISE_TO:SHORT_ALL_IN_DID_NOT_REOPEN_RAISE" in markdown

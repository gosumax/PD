from scripts.build_primary_betting_smoke_report import _action_reasoning_rows


def test_reasoning_report_exposes_required_derived_action_fields():
    report = {
        "events": [
            {
                "provenance_status": "DERIVED_MULTI_EVIDENCE",
                "source_frame_index": 80,
                "street": "preflop",
                "actor": "B",
                "expected_actor": "B",
                "current_bet_before": 1200,
                "owed_before": 1200,
                "stack_before": 5000,
                "stack_after": 3800,
                "previous_street_contribution": 0,
                "total_street_contribution": 1200,
                "candidate_actions_before": ["FOLD", "CALL", "RAISE_TO"],
                "rejected_candidates": [
                    {"action": "RAISE_TO", "reason": "required_response_missing"}
                ],
                "surviving_candidate": {"action": "CALL"},
                "semantic_action": "CALL",
                "reason_codes": ["DERIVED_CALL_FROM_STACK_AND_STREET_CLOSE"],
                "subsequent_event_used_as_evidence": {"type": "FLOP_APPEARED"},
            }
        ],
        "waiting_states": [],
    }

    row = _action_reasoning_rows("H1", report)[0]

    assert row["current_bet"] == 1200
    assert row["amount_owed"] == 1200
    assert row["contribution_after"] == 1200
    assert row["final_resolved_action"] == "CALL"
    assert row["provenance_status"] == "DERIVED_MULTI_EVIDENCE"
    assert row["subsequent_event_used_as_evidence"] == {"type": "FLOP_APPEARED"}


def test_reasoning_report_keeps_ambiguous_slot_unresolved():
    report = {
        "events": [],
        "waiting_states": [
            {
                "state": "MISSING_ACTION_HYPOTHESES_UNRESOLVED",
                "street": "flop",
                "expected_actor": "C",
                "surviving_candidates": ["FOLD", "CHECK"],
                "drop_reason": "multiple_legal_hypotheses",
            }
        ],
    }

    row = _action_reasoning_rows("H2", report)[0]

    assert row["kind"] == "MISSING_OR_REJECTED_ACTION"
    assert row["final_resolved_action"] is None
    assert row["surviving_candidate"] == ["FOLD", "CHECK"]
    assert row["provenance_status"] == "UNRESOLVED"

from __future__ import annotations

from scripts.build_action_bet_training_dataset import collect_opportunities


def test_collect_opportunities_keeps_chat_hint_non_authoritative() -> None:
    smoke = {
        "production_result": {
            "data": {
                "hand": {
                    "assembled_hands": [
                        {
                            "hand_id": "h1",
                            "seat_map": {"2": "Hero"},
                            "preflop_events": [
                                {
                                    "event_type": "calls",
                                    "amount": 7500,
                                    "actor": "Hero",
                                    "expected_actor_seat": 2,
                                    "source": {"source_frame_index": 100},
                                }
                            ],
                            "flop_events": [],
                            "turn_events": [],
                            "river_events": [],
                        }
                    ]
                }
            }
        }
    }

    rows = collect_opportunities(smoke)

    assert rows[0]["seat"] == 2
    assert rows[0]["expected_actor"] is True
    assert rows[0]["chat_hints"][0]["event_type"] == "calls"
    assert "label" not in rows[0]


def test_duplicate_sampler_event_becomes_one_opportunity_with_multiple_hints() -> None:
    event = {
        "event_type": "checks",
        "expected_actor_seat": 1,
        "source": {"source_frame_index": 80},
    }
    smoke = {
        "production_result": {
            "data": {
                "hand": {
                    "assembled_hands": [
                        {
                            "hand_id": "h1",
                            "seat_map": {"1": "P1"},
                            "preflop_events": [event, {**event, "event_type": "folds"}],
                            "flop_events": [],
                            "turn_events": [],
                            "river_events": [],
                        }
                    ]
                }
            }
        }
    }

    rows = collect_opportunities(smoke)

    assert len(rows) == 1
    assert len(rows[0]["chat_hints"]) == 2

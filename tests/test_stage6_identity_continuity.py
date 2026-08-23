from __future__ import annotations

from copy import deepcopy

from app.models.frame_record import FrameResult, SeatInfo
from app.pipeline.hand_aggregator import HandAggregator
from app.pipeline.hand_assembler import HandAssembler
from app.poker.identity_continuity import (
    apply_identity_to_seat_bound_event,
    resolve_multi_hand_identity_continuity,
)
from scripts.build_stage6_identity_temporal_audit import (
    build_stage6_identity_temporal_audit,
)


def _epoch(
    actor: str | None,
    *,
    occupied: bool = True,
    source: str = "table-1",
    sitout: bool = False,
) -> dict:
    row = {
        "source_identity": source,
        "roster": ({3: actor} if actor else {}),
        "occupied_seats": ([3] if occupied else []),
        "empty_seats": ([] if occupied else [3]),
        "seat_states": ({3: {"seat_state": "SITOUT"}} if sitout else {}),
    }
    return row


def _resolve(
    values: dict,
    *,
    transitions: dict | None = None,
) -> dict:
    return resolve_multi_hand_identity_continuity(
        epoch_order=list(values),
        epoch_production_values=values,
        transitions_by_epoch=transitions or {},
        max_gap_hands=4,
    )


def _authoritative_epochs(*epoch_ids: str) -> list[dict]:
    return [
        {
            "epoch_id": epoch_id,
            "start_boundary": {"absolute_frame_index": index * 10},
            "end_boundary": {"absolute_frame_index": (index + 1) * 10},
        }
        for index, epoch_id in enumerate(epoch_ids)
    ]


def test_stage6_known_unknown_same_known_backfills_identity() -> None:
    result = _resolve(
        {"h1": _epoch("GosuMax"), "h2": _epoch(None), "h3": _epoch("GosuMax")}
    )
    middle = result["epoch_values"]["h2"]["identity_by_seat"][3]

    assert middle["actor"] == "GosuMax"
    assert middle["provenance"] == "DERIVED_MULTI_HAND_CONTINUITY"
    assert middle["source_epochs"] == ["h1", "h3"]


def test_stage6_two_unknown_hands_are_backfilled_from_surrounding_identity() -> None:
    result = _resolve(
        {
            "h1": _epoch("GosuMax"),
            "h2": _epoch(None),
            "h3": _epoch(None),
            "h4": _epoch("GosuMax"),
        }
    )

    assert [
        result["epoch_values"][epoch]["identity_by_seat"][3]["actor"]
        for epoch in ("h2", "h3")
    ] == ["GosuMax", "GosuMax"]


def test_stage6_player_left_breaks_identity_continuity() -> None:
    result = _resolve(
        {"h1": _epoch("GosuMax"), "h2": _epoch(None), "h3": _epoch("GosuMax")},
        transitions={"h2": [{"event_type": "player_left", "seat": 3, "actor": "GosuMax"}]},
    )

    assert 3 not in result["epoch_values"]["h2"]["identity_by_seat"]
    assert result["audit"]["continuity_blocked_by_player_left"] == 1


def test_stage6_player_joined_different_actor_same_seat_breaks_continuity() -> None:
    result = _resolve(
        {"h1": _epoch("GosuMax"), "h2": _epoch(None), "h3": _epoch("GosuMax")},
        transitions={
            "h2": [{"event_type": "player_joined", "seat": 3, "actor": "Ivan123"}]
        },
    )

    assert 3 not in result["epoch_values"]["h2"]["identity_by_seat"]
    assert result["audit"]["continuity_blocked_by_player_joined"] == 1


def test_stage6_player_left_different_actor_same_seat_breaks_continuity() -> None:
    result = _resolve(
        {"h1": _epoch("GosuMax"), "h2": _epoch(None), "h3": _epoch("GosuMax")},
        transitions={
            "h2": [{"event_type": "player_left", "seat": 3, "actor": "Ivan123"}]
        },
    )

    assert 3 not in result["epoch_values"]["h2"]["identity_by_seat"]
    assert result["audit"]["continuity_blocked_by_player_left"] == 1


def test_stage6_occupant_changed_same_seat_always_breaks_continuity() -> None:
    for actor in (None, "Ivan123", "GosuMax"):
        result = _resolve(
            {
                "h1": _epoch("GosuMax"),
                "h2": _epoch(None),
                "h3": _epoch("GosuMax"),
            },
            transitions={
                "h2": [{"event_type": "occupant_changed", "seat": 3, "actor": actor}]
            },
        )

        assert 3 not in result["epoch_values"]["h2"]["identity_by_seat"]
        assert result["audit"]["continuity_blocked_by_occupant_changed"] == 1


def test_stage6_empty_seat_transition_breaks_even_if_occupancy_metadata_is_noisy() -> None:
    for event_type in ("empty_seat", "seat_became_empty"):
        result = _resolve(
            {
                "h1": _epoch("GosuMax"),
                "h2": _epoch(None, occupied=True),
                "h3": _epoch("GosuMax"),
            },
            transitions={"h2": [{"event_type": event_type, "seat": 3}]},
        )

        assert 3 not in result["epoch_values"]["h2"]["identity_by_seat"]
        assert result["audit"]["continuity_blocked_by_empty_seat"] == 1


def test_stage6_seat_unknown_unrelated_transition_does_not_break_all_chains() -> None:
    result = _resolve(
        {"h1": _epoch("GosuMax"), "h2": _epoch(None), "h3": _epoch("GosuMax")},
        transitions={
            "h2": [{"event_type": "player_joined", "seat": None, "actor": "Ivan123"}]
        },
    )

    assert result["epoch_values"]["h2"]["identity_by_seat"][3]["actor"] == "GosuMax"


def test_stage6_confident_different_nickname_blocks_backfill() -> None:
    values = {
        "h1": _epoch("GosuMax"),
        "h2": _epoch("Ivan123"),
        "h3": _epoch("GosuMax"),
    }
    result = _resolve(values)

    assert result["epoch_values"]["h2"]["identity_by_seat"][3]["actor"] == "Ivan123"
    assert result["audit"]["continuity_blocked_by_conflicting_nickname"] >= 1


def test_stage6_empty_seat_breaks_identity_continuity() -> None:
    result = _resolve(
        {
            "h1": _epoch("GosuMax"),
            "h2": _epoch(None, occupied=False),
            "h3": _epoch("GosuMax"),
        }
    )

    assert 3 not in result["epoch_values"]["h2"]["identity_by_seat"]
    assert result["audit"]["continuity_blocked_by_empty_seat"] == 1


def test_stage6_sitout_is_occupied_and_preserves_continuity() -> None:
    result = _resolve(
        {
            "h1": _epoch("GosuMax"),
            "h2": _epoch(None, sitout=True),
            "h3": _epoch("GosuMax"),
        }
    )

    assert result["epoch_values"]["h2"]["identity_by_seat"][3]["actor"] == "GosuMax"


def test_stage6_same_nickname_in_different_seat_is_not_continuity() -> None:
    values = {
        "h1": _epoch("GosuMax"),
        "h2": {
            **_epoch(None),
            "roster": {4: "GosuMax"},
            "occupied_seats": [3, 4],
        },
        "h3": _epoch("GosuMax"),
    }
    result = _resolve(values)

    assert 3 not in result["epoch_values"]["h2"]["identity_by_seat"]
    assert result["audit"]["attempted_unsafe_bindings_rejected"] >= 1


def test_stage6_different_source_identity_blocks_backfill() -> None:
    result = _resolve(
        {
            "h1": _epoch("GosuMax", source="table-1"),
            "h2": _epoch(None, source="table-2"),
            "h3": _epoch("GosuMax", source="table-1"),
        }
    )

    assert 3 not in result["epoch_values"]["h2"]["identity_by_seat"]


def test_stage6_identity_upgrade_preserves_physical_event_exactly() -> None:
    event = {
        "event_type": "posts_big_blind",
        "street": "preflop",
        "actor": None,
        "actor_seat": 3,
        "amount": 9_000,
        "source": {"chip_occurrence_id": "chip:1"},
    }
    original = deepcopy(event)
    upgraded = apply_identity_to_seat_bound_event(
        event,
        {
            "seat": 3,
            "actor": "GosuMax",
            "status": "RESOLVED",
            "provenance": "DERIVED_MULTI_HAND_CONTINUITY",
            "confidence": 0.9,
            "source_epochs": ["h1", "h3"],
        },
    )

    assert upgraded["actor"] == "GosuMax"
    assert upgraded["identity_provenance"] == "DERIVED_MULTI_HAND_CONTINUITY"
    for field in ("event_type", "street", "actor_seat", "amount", "source"):
        assert upgraded[field] == original[field]
    assert event == original


def test_stage6_identity_upgrade_cannot_move_event_to_another_seat() -> None:
    event = {
        "event_type": "calls",
        "street": "preflop",
        "actor": None,
        "actor_seat": 3,
        "amount": 9_000,
        "source": {"action_occurrence_id": "action:1"},
    }
    upgraded = apply_identity_to_seat_bound_event(
        event,
        {
            "seat": 4,
            "actor": "GosuMax",
            "status": "RESOLVED",
            "provenance": "DERIVED_MULTI_HAND_CONTINUITY",
            "confidence": 0.9,
        },
    )

    assert upgraded["actor"] is None
    assert upgraded["actor_seat"] == 3
    assert upgraded["identity_provenance"] == "CONTRADICTED_IDENTITY"


def test_stage6_assembler_retains_direct_seat_bound_event_without_actor() -> None:
    hand = HandAssembler().assemble(
        [
            {"event_type": "hand_start", "hand_id": "h1"},
            {
                "event_type": "posts_big_blind",
                "actor": None,
                "actor_seat": 3,
                "amount": 9_000,
                "parse_confidence": 0.99,
                "independent_evidence": True,
                "blind_observation_trusted": True,
            },
        ],
        seat_map={},
        starting_stacks={},
    )["hands"][0]

    retained = hand["forced_bets"][0]
    assert retained["event_type"] == "posts_big_blind"
    assert retained["actor_seat"] == 3
    assert retained["amount"] == 9_000
    assert retained["actor"] is None
    assert retained["identity_provenance"] == "UNRESOLVED_IDENTITY"


def test_stage6_assembler_retains_voluntary_seat_bound_action_without_actor() -> None:
    hand = HandAssembler().assemble(
        [
            {"event_type": "hand_start", "hand_id": "h1"},
            {
                "event_type": "posts_small_blind",
                "actor": "A",
                "actor_seat": 1,
                "amount": 5_000,
                "parse_confidence": 0.99,
                "independent_evidence": True,
                "blind_observation_trusted": True,
            },
            {
                "event_type": "posts_big_blind",
                "actor": "B",
                "actor_seat": 2,
                "amount": 10_000,
                "parse_confidence": 0.99,
                "independent_evidence": True,
                "blind_observation_trusted": True,
            },
            {
                "event_type": "calls",
                "street": "preflop",
                "actor": None,
                "actor_seat": 3,
                "amount": 9_000,
                "parse_confidence": 0.99,
                "independent_evidence": True,
            },
        ],
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 100_000, "B": 100_000},
    )["hands"][0]

    retained = next(
        row for row in hand["preflop_events"] if row["event_type"] == "calls"
    )
    assert retained["event_type"] == "calls"
    assert retained["actor_seat"] == 3
    assert retained["amount"] == 9_000
    assert retained["actor"] is None
    assert retained["identity_provenance"] == "UNRESOLVED_IDENTITY"
    assert retained["state_mutation_applied"] is False
    assert not any(row.get("inferred") for row in hand["preflop_events"])
    assert hand["preflop_legality"]["counters"][
        "seat_bound_identity_unresolved_state_mutations"
    ] == 0


def test_stage6_blind_rotation_binds_seat_but_not_unproved_nickname() -> None:
    events = [
        {
            "event_type": "posts_small_blind",
            "actor": "KnownSB",
            "actor_seat": 1,
            "actor_seat_source": "ACTION_OCCURRENCE_KNOWN_ROSTER",
            "amount": 5_000,
            "parse_confidence": 0.99,
            "independent_evidence": True,
            "blind_observation_trusted": True,
            "authoritative_epoch_id": "h1",
        },
        {
            "event_type": "posts_big_blind",
            "actor": None,
            "amount": 10_000,
            "parse_confidence": 0.99,
            "independent_evidence": True,
            "blind_observation_trusted": True,
            "authoritative_epoch_id": "h1",
        },
    ]
    result = HandAssembler(max_seats=8).assemble(
        events,
        seat_map={1: "KnownSB", 2: "UnprovedGlobalNickname"},
        starting_stacks={"KnownSB": 100_000, "UnprovedGlobalNickname": 100_000},
        epoch_production_values={
            "h1": {
                "roster": {1: "KnownSB"},
                "identity_by_seat": {
                    1: {
                        "seat": 1,
                        "actor": "KnownSB",
                        "status": "RESOLVED",
                        "confidence": 1.0,
                        "provenance": "DIRECT_IDENTITY",
                    }
                },
                "occupied_seats": [1, 2],
            }
        },
    )
    hand = result["hands"][0]
    big_blind = next(
        row for row in hand["forced_bets"] if row["event_type"] == "posts_big_blind"
    )

    assert big_blind["actor_seat"] == 2
    assert big_blind["actor"] is None
    assert big_blind["identity_provenance"] == "UNRESOLVED_IDENTITY"
    assert big_blind["amount"] == 10_000


def test_stage6_identity_temporal_artifact_reports_retained_unknown_and_blocks() -> None:
    smoke = {
        "production_result": {
            "data": {
                "hand": {
                    "assembled_hands": [
                        {
                            "hand_id": "h1",
                            "forced_bets": [
                                {
                                    "event_type": "posts_big_blind",
                                    "street": "preflop",
                                    "actor": None,
                                    "actor_seat": 3,
                                    "amount": 9_000,
                                    "identity_provenance": "UNRESOLVED_IDENTITY",
                                }
                            ],
                            "primary_betting_report": {
                                "mandatory_missing_action_slots": [
                                    {
                                        "actor": "A",
                                        "street": "flop",
                                        "blocker": True,
                                    }
                                ]
                            },
                        }
                    ],
                    "hand_assembly_report": {
                        "identity_continuity": {
                            "direct_identities": 2,
                            "unresolved_identities": 1,
                            "multi_hand_continuity_derived_identities": 0,
                            "derived_identity_candidates_total": 3,
                            "derived_identity_candidates_applied": 1,
                            "derived_identity_candidates_shadow_only": 2,
                            "derived_identity_candidates_blocked_no_chain_anchor": 1,
                            "derived_identity_candidates_blocked_transition": 1,
                            "derived_identity_candidates_blocked_conflict": 0,
                            "derived_identity_candidates_blocked_source_change": 0,
                            "continuity_blocked_by_player_left": 1,
                            "attempted_unsafe_bindings_rejected": 1,
                        },
                        "stage6_future_hand_reconciliation": {
                            "rows": [
                                {
                                    "accepted": False,
                                    "constraint_report": {
                                        "decisions": [
                                            {
                                                "decision": "MATH_IDENTITY_CONTINUITY_UNPROVEN"
                                            }
                                        ]
                                    },
                                }
                            ]
                        },
                    },
                }
            }
        }
    }
    report = build_stage6_identity_temporal_audit(fresh_smoke=smoke)
    identity = report["identity_audit"]
    temporal = report["temporal_audit"]

    assert identity["direct_identities"] == 2
    assert identity["unresolved_seat_bound_events_retained"] == 1
    assert identity["continuity_blocked_by_player_left"] == 1
    assert identity["attempted_unsafe_bindings_rejected"] == 1
    assert identity["derived_identity_candidates_total"] == 3
    assert identity["derived_identity_candidates_applied"] == 1
    assert identity["derived_identity_candidates_shadow_only"] == 2
    assert identity["derived_identity_candidates_blocked_no_chain_anchor"] == 1
    assert identity["derived_identity_candidates_blocked_transition"] == 1
    assert temporal["candidates_rejected_by_temporal_continuity"] == 1
    assert temporal["unresolved_after_exhausting_safe_constraints"][
        "mandatory_action_slot_count"
    ] == 1


def test_stage6_production_aggregator_applies_multi_hand_identity_before_assembly() -> None:
    epochs = _authoritative_epochs("h1", "h2", "h3")
    values = {
        "h1": {
            "roster": {3: "GosuMax"},
            "occupied_seats": [3],
            "provenance": {
                3: {
                    "effective": {
                        "occupied": True,
                        "nickname": "GosuMax",
                        "nickname_source": "OPENAI_HIGH_CONFIDENCE",
                    }
                }
            },
        },
        "h2": {"roster": {}, "occupied_seats": [3]},
        "h3": {"roster": {3: "GosuMax"}, "occupied_seats": [3]},
    }
    aggregator = HandAggregator()
    resolved = aggregator._resolve_epoch_identity_continuity(
        [],
        authoritative_epochs=epochs,
        epoch_production_values=values,
    )

    assert resolved["h2"]["identity_by_seat"][3]["actor"] == "GosuMax"
    assert resolved["h2"]["identity_by_seat"][3]["provenance"] == (
        "DERIVED_MULTI_HAND_CONTINUITY"
    )
    assert aggregator._identity_continuity_report[
        "multi_hand_continuity_derived_identities"
    ] == 1
    assert aggregator._identity_continuity_report[
        "derived_identity_candidates_applied"
    ] == 1


def test_stage6_unrelated_authoritative_snapshot_does_not_unlock_other_chain() -> None:
    epoch_ids = ("h1", "h2", "h3", "h20")
    values = {
        "h1": _epoch("GosuMax"),
        "h2": _epoch(None),
        "h3": _epoch("GosuMax"),
        "h20": {
            "source_identity": "table-1",
            "authoritative_roster": {7: "OtherPlayer"},
            "occupied_seats": [7],
        },
    }
    aggregator = HandAggregator()

    resolved = aggregator._resolve_epoch_identity_continuity(
        [],
        authoritative_epochs=_authoritative_epochs(*epoch_ids),
        epoch_production_values=values,
    )

    assert 3 not in resolved["h2"].get("identity_by_seat", {})
    report = aggregator._identity_continuity_report
    assert report["derived_identity_candidates_applied"] == 0
    assert report["derived_identity_candidates_shadow_only"] == 1
    assert report["derived_identity_candidates_blocked_no_chain_anchor"] == 1


def test_stage6_only_chain_with_authoritative_anchor_is_applied() -> None:
    epoch_ids = ("a1", "a2", "a3", "b1", "b2", "b3")
    values = {
        "a1": {
            "source_identity": "table-1",
            "authoritative_roster": {3: "GosuMax"},
            "occupied_seats": [3],
        },
        "a2": {"source_identity": "table-1", "occupied_seats": [3]},
        "a3": _epoch("GosuMax"),
        "b1": {
            "source_identity": "table-1",
            "roster": {5: "Ivan123"},
            "occupied_seats": [5],
        },
        "b2": {"source_identity": "table-1", "occupied_seats": [5]},
        "b3": {
            "source_identity": "table-1",
            "roster": {5: "Ivan123"},
            "occupied_seats": [5],
        },
    }
    aggregator = HandAggregator()

    resolved = aggregator._resolve_epoch_identity_continuity(
        [],
        authoritative_epochs=_authoritative_epochs(*epoch_ids),
        epoch_production_values=values,
    )

    assert resolved["a2"]["identity_by_seat"][3]["actor"] == "GosuMax"
    assert 5 not in resolved["b2"].get("identity_by_seat", {})
    report = aggregator._identity_continuity_report
    assert report["application_mode"] == "CHAIN_SCOPED_AUTHORITATIVE_ANCHORS"
    assert report["derived_identity_candidates_total"] == 2
    assert report["derived_identity_candidates_applied"] == 1
    assert report["derived_identity_candidates_shadow_only"] == 1
    assert report["derived_identity_candidates_blocked_no_chain_anchor"] == 1
    applied = report["applied_identity_rows"][0]
    assert applied["anchor_epochs"] == ["a1"]
    assert applied["anchor_provenance"] == ["AUTHORITATIVE_ROSTER"]
    assert applied["seat"] == 3
    assert applied["actor"] == "GosuMax"
    assert applied["gap_epochs"] == ["a2"]


def test_stage6_chain_anchor_does_not_cross_seats() -> None:
    values = {
        "h1": {
            "source_identity": "table-1",
            "authoritative_roster": {3: "GosuMax"},
            "roster": {4: "GosuMax"},
            "occupied_seats": [3, 4],
        },
        "h2": {"source_identity": "table-1", "occupied_seats": [4]},
        "h3": {
            "source_identity": "table-1",
            "roster": {4: "GosuMax"},
            "occupied_seats": [4],
        },
    }
    aggregator = HandAggregator()

    resolved = aggregator._resolve_epoch_identity_continuity(
        [],
        authoritative_epochs=_authoritative_epochs("h1", "h2", "h3"),
        epoch_production_values=values,
    )

    assert 4 not in resolved["h2"].get("identity_by_seat", {})
    assert aggregator._identity_continuity_report[
        "derived_identity_candidates_blocked_no_chain_anchor"
    ] == 1


def test_stage6_chain_anchor_does_not_cross_source_identity() -> None:
    values = {
        "h1": {
            "source_identity": "table-1",
            "authoritative_roster": {3: "GosuMax"},
            "occupied_seats": [3],
        },
        "h2": {"source_identity": "table-2", "occupied_seats": [3]},
        "h3": _epoch("GosuMax", source="table-1"),
    }
    aggregator = HandAggregator()

    resolved = aggregator._resolve_epoch_identity_continuity(
        [],
        authoritative_epochs=_authoritative_epochs("h1", "h2", "h3"),
        epoch_production_values=values,
    )

    assert 3 not in resolved["h2"].get("identity_by_seat", {})
    report = aggregator._identity_continuity_report
    assert report["derived_identity_candidates_applied"] == 0
    assert report["derived_identity_candidates_blocked_source_change"] == 1


def test_stage6_offline_epochs_report_same_hand_identity_without_applying_it() -> None:
    frames = [
        FrameResult(
            parser_meta={"frame_index": frame_index},
            table_context={"seat_map": {3: "GosuMax"}},
            seats=[
                SeatInfo(
                    seat_no=3,
                    nick="GosuMax",
                    seat_active=True,
                    in_hand=True,
                )
            ],
        )
        for frame_index in (10, 20)
    ]
    aggregator = HandAggregator()

    resolved = aggregator._resolve_epoch_identity_continuity(
        frames,
        authoritative_epochs=[
            {
                "epoch_id": "h1",
                "start_boundary": {"absolute_frame_index": 0},
                "end_boundary": {"absolute_frame_index": 30},
            }
        ],
        epoch_production_values=None,
    )

    assert resolved == {}
    assert aggregator._identity_continuity_report["status"] == (
        "shadow_no_authoritative_snapshot_values"
    )
    assert aggregator._identity_continuity_report["application_mode"] == "SHADOW_ONLY"
    assert aggregator._identity_continuity_report[
        "same_hand_stable_identities"
    ] == 1
    assert aggregator._identity_continuity_report[
        "shadow_identity_candidates_not_applied"
    ] == 1
    candidate = aggregator._identity_continuity_report[
        "same_hand_candidate_rows"
    ][0]
    assert candidate["actor"] == "GosuMax"
    assert candidate["provenance"] == "DERIVED_SAME_HAND_STABLE_SEAT_OCCUPANT"

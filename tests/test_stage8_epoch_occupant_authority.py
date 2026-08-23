"""Stage 8: authoritative HandEpoch and bounded occupant identity contracts."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from app.event_core import (
    HandEpochAuthorityMode,
    HandEpochAuthorityStatus,
    create_source_identity,
    create_table_identity,
)
from app.models.frame_record import FrameResult
from app.models.hand_record import HandRecord
from app.pipeline.complete_hand_record import canonicalize_cross_hand_identities
from app.pipeline.hand_aggregator import HandAggregator
from app.pipeline.hand_assembler import HandAssembler
from app.pipeline.hand_pipeline import HandPipeline
from app.pipeline.hand_start_snapshot import HandStartSnapshotSettings, SnapshotMode
from app.poker.identity_continuity import (
    apply_identity_to_seat_bound_event,
    resolve_multi_hand_identity_continuity,
)
from app.poker.primary_betting import build_future_hand_stack_constraints


SOURCE = "src-stage8|table-stage8"


def _epoch(epoch_id: str, start: int, end: int | None, ordinal: int) -> dict[str, Any]:
    return {
        "epoch_id": epoch_id,
        "sequence_ordinal": ordinal,
        "table_identity": {"source_id": "src-stage8", "table_id": "table-stage8"},
        "start_boundary": {"absolute_frame_index": start},
        "end_boundary": (
            {"absolute_frame_index": end} if end is not None else None
        ),
        "status": "closed" if end is not None else "open",
    }


def _event(frame: int, kind: str, actor: str = "A", *, epoch: str | None = None) -> dict:
    row = {
        "event_type": kind,
        "nick_resolved": actor,
        "actor": actor,
        "_source_frame_index": frame,
        "raw_line": f"{actor} {kind}",
        "normalized_line": f"{actor} {kind}",
    }
    if epoch:
        row["authoritative_epoch_id"] = epoch
    return row


def _identity(actor: str, seat: int) -> dict:
    return {
        "seat": seat,
        "actor": actor,
        "status": "RESOLVED",
        "confidence": 1.0,
        "provenance": "AUTHORITATIVE_CURRENT_EPOCH_ROSTER",
    }


def _values(actor: str | None = "A", *, source: str = SOURCE, sitout: bool = False) -> dict:
    value: dict[str, Any] = {
        "source_identity": source,
        "occupied_seats": [1],
    }
    if actor is not None:
        value["identity_by_seat"] = {1: _identity(actor, 1)}
        value["authoritative_roster"] = {1: actor}
    if sitout:
        value["seat_states"] = {1: {"seat_state": "SITOUT"}}
    return value


def _resolve(
    rows: list[tuple[str, dict]],
    *,
    transitions: dict[str, list[dict]] | None = None,
) -> dict[str, Any]:
    result = resolve_multi_hand_identity_continuity(
        epoch_order=[epoch for epoch, _ in rows],
        epoch_production_values={epoch: value for epoch, value in rows},
        transitions_by_epoch=transitions or {},
    )
    return result


def _occupant(interval: str | None, actor: str = "A", *, source: str = SOURCE) -> dict:
    return {
        "seat": 1,
        "actor": actor,
        "status": "PROVEN" if interval else "UNKNOWN",
        "source_identity": source,
        "interval_id": interval,
    }


def _contract_hand(name: str, interval: str | None, *, source: str = SOURCE) -> dict:
    return {
        "hand_id": name,
        "authoritative_epoch_id": name,
        "source_identity": source,
        "seat_map": {1: name},
        "occupant_continuity_contract": "occupant-interval.v1",
        "occupant_by_seat": {1: _occupant(interval, name, source=source)},
    }


def test_handtracker_success_is_passed_as_authoritative_epoch(monkeypatch) -> None:
    source = create_source_identity(stable_key="stage8-success", source_kind="synthetic")
    table = create_table_identity(source, table_slot=0, layout_profile="stage8")
    pipeline = HandPipeline(
        use_ocr_stub=True,
        replay_mode=True,
        authoritative_hand_epochs=True,
        shadow_hand_tracking=True,
        shadow_source_identity=source,
        shadow_table_identity=table,
        hand_start_snapshot_settings=HandStartSnapshotSettings(mode=SnapshotMode.OFF),
    )
    epochs = [_epoch("epoch-a", 0, None, 0)]
    monkeypatch.setattr(pipeline, "_run_shadow_hand_tracking", lambda *_a, **_k: {"epochs": epochs})
    captured: dict[str, Any] = {}

    def aggregate(_frames, **kwargs):
        captured.update(kwargs)
        return HandRecord(
            hand_assembly_report={
                "hand_epoch_membership": {"events_resolved": 1}
            }
        )

    monkeypatch.setattr(pipeline.aggregator, "aggregate_frames", aggregate)
    result = pipeline.parse_hand_from_frame_results(
        [FrameResult(parser_meta={"frame_index": 0})]
    )
    assert captured["authoritative_epochs"] == epochs
    assert captured["hand_epoch_mode"] is HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH
    assert result.boundary_authority["status"] == "AUTHORITATIVE_HANDEPOCH"


def test_handtracker_failure_is_explicit_boundary_unresolved(monkeypatch) -> None:
    source = create_source_identity(stable_key="stage8-failure", source_kind="synthetic")
    table = create_table_identity(source, table_slot=0, layout_profile="stage8")
    pipeline = HandPipeline(
        use_ocr_stub=True,
        replay_mode=True,
        authoritative_hand_epochs=True,
        shadow_hand_tracking=True,
        shadow_source_identity=source,
        shadow_table_identity=table,
        hand_start_snapshot_settings=HandStartSnapshotSettings(mode=SnapshotMode.OFF),
    )

    def fail(*_args, **_kwargs):
        raise RuntimeError("tracker failed")

    monkeypatch.setattr(pipeline, "_run_shadow_hand_tracking", fail)
    result = pipeline.parse_hand_from_frame_results(
        [FrameResult(parser_meta={"frame_index": 0})]
    )
    assert result.success is False
    assert result.hand is None
    assert result.boundary_authority["status"] == "BOUNDARY_UNRESOLVED"
    assert result.boundary_authority["legacy_fallback_promoted_to_authority"] == 0


def test_authoritative_failure_never_promotes_legacy_segmentation() -> None:
    result = HandAssembler().assemble(
        [_event(0, "posts_small_blind"), _event(1, "posts_big_blind", "B")],
        seat_map={1: "A", 2: "B"},
        hand_epoch_mode=HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH,
    )
    authority = result["report"]["epoch_authoritative_assembly"]
    assert result["hands"] == []
    assert authority["legacy_fallback_attempted"] == 2
    assert authority["legacy_fallback_promoted_to_authority"] == 0
    assert authority["boundary_unresolved_events"] == 2


def test_event_cannot_belong_to_two_authoritative_epochs() -> None:
    aggregator = HandAggregator()
    rows = aggregator._assign_authoritative_epoch_membership(
        [_event(10, "folds")],
        authoritative_epochs=[
            _epoch("a", 0, 20, 0),
            _epoch("b", 0, 20, 1),
        ],
        hand_epoch_mode=HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH,
    )
    assert rows[0].get("authoritative_epoch_id") is None
    assert rows[0]["hand_epoch_authority_status"] == "BOUNDARY_UNRESOLVED"
    assert aggregator._epoch_membership_report["conflicting_memberships"] == 2 - 1


def test_event_outside_resolved_epoch_has_no_authority() -> None:
    row = HandAggregator()._assign_authoritative_epoch_membership(
        [_event(30, "folds")],
        authoritative_epochs=[_epoch("a", 0, 20, 0)],
        hand_epoch_mode=HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH,
    )[0]
    assert row.get("authoritative_epoch_id") is None
    assert row["hand_epoch_authority_reason"] == "event_outside_resolved_authoritative_epoch"


def test_next_epoch_start_closes_previous_open_membership() -> None:
    rows = HandAggregator()._assign_authoritative_epoch_membership(
        [_event(29, "folds"), _event(30, "folds", "B")],
        authoritative_epochs=[
            _epoch("a", 0, None, 0),
            _epoch("b", 30, None, 1),
        ],
        hand_epoch_mode=HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH,
    )
    assert [row["authoritative_epoch_id"] for row in rows] == ["a", "b"]
    assert rows[0]["authoritative_epoch_end_frame"] == 30


def test_stable_same_seat_actor_has_one_occupant_interval() -> None:
    result = _resolve([("h1", _values()), ("h2", _values())])
    left = result["epoch_values"]["h1"]["occupant_by_seat"][1]
    right = result["epoch_values"]["h2"]["occupant_by_seat"][1]
    assert left["interval_id"] == right["interval_id"]
    assert right["continuity_from_previous"] == "PROVEN"


@pytest.mark.parametrize(
    "event_type",
    ["player_left", "player_joined", "occupant_changed", "empty_seat", "seat_became_empty"],
)
def test_same_seat_break_events_split_occupant_interval(event_type: str) -> None:
    result = _resolve(
        [("h1", _values()), ("h2", _values())],
        transitions={"h2": [{"event_type": event_type, "seat": 1, "actor": "A"}]},
    )
    left = result["epoch_values"]["h1"]["occupant_by_seat"][1]
    right = result["epoch_values"]["h2"]["occupant_by_seat"][1]
    assert left["interval_id"] != right["interval_id"]
    assert right["continuity_from_previous"] == "BROKEN"


def test_sitout_preserves_occupant_continuity() -> None:
    result = _resolve([("h1", _values()), ("h2", _values(sitout=True))])
    assert result["epoch_values"]["h2"]["occupant_by_seat"][1][
        "continuity_from_previous"
    ] == "PROVEN"


def test_transition_on_other_known_seat_does_not_break_target() -> None:
    result = _resolve(
        [("h1", _values()), ("h2", _values())],
        transitions={"h2": [{"event_type": "player_left", "seat": 2, "actor": "B"}]},
    )
    assert result["epoch_values"]["h2"]["occupant_by_seat"][1][
        "continuity_from_previous"
    ] == "PROVEN"


def test_seatless_unrelated_transition_does_not_break_all_chains() -> None:
    result = _resolve(
        [("h1", _values()), ("h2", _values())],
        transitions={"h2": [{"event_type": "player_left", "actor": "Other"}]},
    )
    assert result["epoch_values"]["h2"]["occupant_by_seat"][1][
        "continuity_from_previous"
    ] == "PROVEN"


def _nick_hand(hand_id: str, nick: str, interval: str, *, source: str = SOURCE, seat: int = 1) -> dict:
    return {
        "hand_id": hand_id,
        "authoritative_epoch_id": hand_id,
        "source_identity": source,
        "seat_map": {seat: nick},
        "active_players_at_hand_start": [nick],
        "starting_stacks": {nick: 100},
        "occupant_continuity_contract": "occupant-interval.v1",
        "occupant_by_seat": {
            seat: {
                "seat": seat,
                "actor": nick,
                "status": "PROVEN",
                "source_identity": source,
                "interval_id": interval,
            }
        },
    }


def test_ocr_variants_inside_proven_interval_may_canonicalize() -> None:
    hands = [
        _nick_hand("h1", "G0suMax", "i1"),
        _nick_hand("h2", "GosuMax", "i1"),
        _nick_hand("h3", "GosuMax", "i1"),
    ]
    report = canonicalize_cross_hand_identities(hands)
    assert hands[0]["seat_map"][1] == "GosuMax"
    assert report["aliases"][0]["occupant_interval_id"] == "i1"


def test_ocr_variant_across_occupant_change_is_not_canonicalized() -> None:
    hands = [
        _nick_hand("h1", "GosuMax", "old"),
        _nick_hand("h2", "GosuMax", "old"),
        _nick_hand("h3", "GosuMox", "new"),
    ]
    report = canonicalize_cross_hand_identities(hands)
    assert hands[2]["seat_map"][1] == "GosuMox"
    assert report["blocked_by_occupant_change"] == 1


def test_new_player_same_seat_does_not_inherit_old_dominant_nick() -> None:
    hands = [
        _nick_hand("h1", "GosuMax", "old"),
        _nick_hand("h2", "GosuMax", "old"),
        _nick_hand("h3", "G0su", "new"),
    ]
    canonicalize_cross_hand_identities(hands)
    assert hands[2]["seat_map"][1] == "G0su"


def test_same_nickname_different_seat_does_not_join_intervals() -> None:
    hands = [
        _nick_hand("h1", "SameNick", "seat-1", seat=1),
        _nick_hand("h2", "SameNick", "seat-2", seat=2),
    ]
    report = canonicalize_cross_hand_identities(hands)
    assert report["aliases"] == []


def test_different_source_identity_does_not_canonicalize() -> None:
    hands = [
        _nick_hand("h1", "GosuMax", "i1", source="source-a"),
        _nick_hand("h2", "G0suMax", "i1", source="source-b"),
    ]
    report = canonicalize_cross_hand_identities(hands)
    assert hands[1]["seat_map"][1] == "G0suMax"
    assert report["blocked_by_source_change"] == 1


def _assemble_carry(interval_a: str | None, interval_b: str | None, *, actor_b: str = "A") -> dict:
    rows = [
        {**_event(0, "posts_small_blind", "A", epoch="h1"), "amount": 50},
        {**_event(1, "posts_big_blind", "B", epoch="h1"), "amount": 100},
        {**_event(30, "posts_small_blind", actor_b, epoch="h2"), "amount": 50},
    ]
    return HandAssembler().assemble(
        rows,
        seat_map={1: "A", 2: "B"},
        starting_stacks={"A": 1000, "B": 1000},
        hand_epoch_mode=HandEpochAuthorityMode.AUTHORITATIVE_HANDEPOCH,
        epoch_production_values={
            "h1": {
                "source_identity": SOURCE,
                "roster": {1: "A", 2: "B"},
                "occupant_continuity_contract": "occupant-interval.v1",
                "occupant_by_seat": {1: _occupant(interval_a), 2: _occupant("b")},
            },
            "h2": {
                "source_identity": SOURCE,
                "roster": {1: actor_b, 2: "B"},
                "occupant_continuity_contract": "occupant-interval.v1",
                "occupant_by_seat": {1: _occupant(interval_b, actor_b), 2: _occupant("b")},
            },
        },
    )


def test_same_proven_occupant_may_receive_safe_stack_carry() -> None:
    result = _assemble_carry("same", "same")
    assert result["hands"][1]["starting_stacks"]["A"] == 950
    assert result["report"]["occupant_stack_carry"]["applied"] >= 1


def test_occupant_change_blocks_stack_carry() -> None:
    result = _assemble_carry("old", "new")
    assert "A" not in result["hands"][1]["starting_stacks"]
    assert result["report"]["occupant_stack_carry"]["blocked_occupant_change"] >= 1


def test_player_left_joined_new_actor_blocks_old_stack_carry() -> None:
    result = _assemble_carry("old", "new", actor_b="C")
    assert "A" not in result["hands"][1]["starting_stacks"]
    assert "C" not in result["hands"][1]["starting_stacks"]


def test_unknown_occupant_continuity_blocks_authoritative_carry() -> None:
    result = _assemble_carry("old", None)
    assert "A" not in result["hands"][1]["starting_stacks"]
    assert result["report"]["occupant_stack_carry"]["blocked_unresolved_identity"] >= 1


def test_sitout_same_interval_does_not_automatically_block_carry() -> None:
    result = _assemble_carry("same", "same")
    result["hands"][1]["occupant_by_seat"][1]["seat_state"] = "SITOUT"
    assert result["hands"][1]["starting_stacks"]["A"] == 950


def _future_hands(interval_previous: str | None, interval_next: str | None) -> tuple[dict, dict]:
    previous = {
        "hand_id": "h1",
        "authoritative_epoch_id": "h1",
        "occupant_continuity_contract": "occupant-interval.v1",
        "occupant_by_seat": {1: _occupant(interval_previous)},
        "canonical_hand_start_state": {
            "locked": True,
            "seat_to_player": {1: "A"},
            "seats": {1: {"pre_forced_stack": 1000}},
            "starting_stacks_pre_forced": {"A": 1000},
        },
        "primary_betting_report": {
            "mandatory_missing_action_slots": [
                {"actor": "A", "seat": 1, "street": "preflop", "blocker": True}
            ]
        },
        "primary_betting_events": [],
    }
    following = {
        "hand_id": "h2",
        "authoritative_epoch_id": "h2",
        "occupant_continuity_contract": "occupant-interval.v1",
        "occupant_by_seat": {1: _occupant(interval_next)},
        "canonical_hand_start_state": {
            "locked": True,
            "seat_to_player": {1: "A"},
            "seats": {
                1: {
                    "pre_forced_stack": 900,
                    "stack_provenance": "trusted_visual",
                    "stack_confidence": "HIGH",
                }
            },
        },
        "hand_start_stack_baseline": {
            "seats": {
                1: {
                    "baseline_source": "current_epoch_hand_start_snapshot",
                    "carry_from_previous_hand": False,
                }
            }
        },
    }
    return previous, following


def test_future_stack_cannot_constrain_previous_player_after_change() -> None:
    previous, following = _future_hands("old", "new")
    constraints, report = build_future_hand_stack_constraints(previous, following)
    assert constraints == []
    assert report["future_constraints_blocked_identity"] == 1


def test_same_epoch_seat_bound_action_may_gain_actor_only() -> None:
    event = {
        "event_type": "calls",
        "actor_seat": 1,
        "amount": 100,
        "street": "preflop",
        "source_occurrence_id": "occ-1",
    }
    upgraded = apply_identity_to_seat_bound_event(event, _identity("A", 1))
    assert upgraded["actor"] == "A"
    for key in ("event_type", "actor_seat", "amount", "street", "source_occurrence_id"):
        assert upgraded[key] == event[key]


def test_identity_layer_cannot_move_action_to_another_seat() -> None:
    event = {"event_type": "folds", "actor_seat": 1, "amount": 0, "street": "preflop"}
    upgraded = apply_identity_to_seat_bound_event(event, _identity("B", 2))
    assert upgraded["actor_seat"] == 1
    assert upgraded.get("actor") is None
    assert upgraded["identity_provenance"] == "CONTRADICTED_IDENTITY"


def test_frozen_identity_projection_never_substitutes_physical_seat() -> None:
    projected = HandAggregator._apply_frozen_epoch_actors(
        [{"authoritative_epoch_id": "h1", "actor_seat": 1, "event_type": "calls"}],
        [{
            "authoritative_epoch_id": "h1",
            "preflop_events": [{"actor_seat": 2, "source": {"event_index": 0}}],
        }],
        epoch_production_values={"h1": {"roster": {2: "B"}}},
    )
    assert projected[0]["actor_seat"] == 1
    assert projected[0].get("actor") is None


def test_next_hand_identity_cannot_bind_prior_hand_action() -> None:
    frame = FrameResult(
        parser_meta={
            "frame_index": 10,
            "chat_reconstruction_debug": {
                "new_messages": ["NewGuy folds"],
                "new_message_occurrence_ids": ["occ-h1"],
            },
        }
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("h1", 0, 20, 0), _epoch("h2", 20, None, 1)],
        epoch_production_values={"h2": {"roster": {1: "NewGuy"}}},
    )
    assert report["recovered_action_occurrences"] == 0
    assert frame.table_context.chat_events == []


def test_occupant_change_prevents_cross_boundary_action_identity_reuse() -> None:
    old = _contract_hand("OldGuy", "old")
    new = _contract_hand("NewGuy", "new")
    old["seat_map"] = {1: "OldGuy"}
    new["seat_map"] = {1: "NewGuy"}
    event = {
        "event_type": "folds",
        "actor": "OldGuy",
        "actor_seat": 1,
        "street": "preflop",
    }
    upgraded = apply_identity_to_seat_bound_event(event, new["occupant_by_seat"][1])
    assert upgraded["actor"] == "OldGuy"
    assert upgraded["identity_provenance"] == "CONTRADICTED_IDENTITY"
    assert old["occupant_by_seat"][1]["interval_id"] != new["occupant_by_seat"][1]["interval_id"]


def test_malformed_identity_reparse_fails_closed_without_aborting_hand(
    monkeypatch,
) -> None:
    retained = {
        "event_type": "calls",
        "amount": 100,
        "street": "preflop",
        "actor_seat": 1,
        "action_occurrence_id": "occ:malformed",
    }
    frame = FrameResult(
        parser_meta={
            "frame_index": 5,
            "chat_reconstruction_debug": {
                "new_messages": ["malformed retained occurrence"],
                "new_message_occurrence_ids": ["occ:malformed"],
            },
        },
        table_context={
            "chat_reconstruction_new_lines": ["malformed retained occurrence"],
            "chat_events": [retained],
        },
    )
    aggregator = HandAggregator()

    def broken_reparse(*args, **kwargs):
        raise IndexError("malformed occurrence token layout")

    monkeypatch.setattr(
        aggregator.chat_parser, "parse_action_occurrences", broken_reparse
    )
    report = aggregator._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("h1", 0, 10, 1)],
        epoch_production_values={"h1": _values("A")},
    )

    assert report["status"] == "applied"
    assert report["occurrence_parse_errors"] == 1
    assert report["rejection_reasons"] == {
        "occurrence_reparse_error:IndexError": 1
    }
    assert frame.table_context.chat_events == [retained]

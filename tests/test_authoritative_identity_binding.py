from __future__ import annotations

from app.models.frame_record import FrameResult, ParserMeta, SeatInfo, TableContext
from app.pipeline.hand_aggregator import HandAggregator


def _frame(
    frame_index: int,
    message: str,
    *,
    occurrence_id: str,
    transient_roster: dict[int, str] | None = None,
) -> FrameResult:
    return FrameResult(
        parser_meta=ParserMeta(
            frame_index=frame_index,
            chat_reconstruction_debug={
                "new_messages": [message],
                "new_message_occurrence_ids": [occurrence_id],
            },
        ),
        table_context=TableContext(
            seat_map=dict(transient_roster or {}),
            chat_reconstruction_new_lines=[message],
            chat_events=[],
        ),
        seats=[
            SeatInfo(seat_no=seat, nick=nick, nick_raw=nick, seat_active=True)
            for seat, nick in dict(transient_roster or {}).items()
        ],
    )


def _epoch(epoch_id: str, start: int, end: int | None) -> dict:
    return {
        "epoch_id": epoch_id,
        "start_boundary": {"absolute_frame_index": start},
        "end_boundary": (
            {"absolute_frame_index": end} if end is not None else None
        ),
    }


def test_canonical_actor_survives_transient_garbage_roster() -> None:
    frame = _frame(
        120,
        "[2:01] @ StablePlayer ypasuneaer 1 250",
        occurrence_id="occ:canonical-call",
        transient_roster={3: ".bad"},
    )
    aggregator = HandAggregator()

    report = aggregator._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values={
            "epoch-a": {
                "roster": {3: "StablePlayer"},
                "provenance": {
                    3: {
                        "local": {"nickname": ".bad"},
                        "effective": {"nickname": "StablePlayer"},
                    }
                },
            }
        },
    )

    assert report["recovered_action_occurrences"] == 1
    assert len(frame.table_context.chat_events) == 1
    event = frame.table_context.chat_events[0]
    assert event["event_type"] == "calls"
    assert event["nick_raw"] == "StablePlayer"
    assert event["nick_resolved"] == "StablePlayer"
    assert event["actor_seat"] == 3
    assert event["identity_resolution_source"] == "AUTHORITATIVE_CURRENT_EPOCH_ROSTER"


def test_unchanged_effective_identity_survives_conditional_roster_patch() -> None:
    frame = _frame(
        120,
        "[2:01] @ StablePlayer raises to 4 800 all-in from pot",
        occurrence_id="occ:effective-snapshot-raise",
        transient_roster={3: "StablePlayer"},
    )
    aggregator = HandAggregator()
    epoch_values = {
        "epoch-a": {
            # Conditional mode exposes only changed production values here.
            "roster": {2: "ChangedPlayer"},
            "provenance": {
                2: {
                    "effective": {
                        "occupied": True,
                        "nickname": "ChangedPlayer",
                    }
                },
                3: {
                    "local": {"nickname": "StablePlayer"},
                    "api": {"nickname": "StablePlayer"},
                    "effective": {
                        "occupied": True,
                        "nickname": "StablePlayer",
                    },
                },
            },
        }
    }

    report = aggregator._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values=epoch_values,
    )
    canonical = aggregator._merge_canonical_events(
        [frame], authoritative_epochs=[_epoch("epoch-a", 100, 200)]
    )
    canonical = aggregator._apply_frozen_epoch_actors(
        canonical, [], epoch_production_values=epoch_values
    )

    assert report["recovered_action_occurrences"] == 1
    assert len(canonical) == 1
    event = canonical[0]
    assert event["event_type"] == "raises_to"
    assert event["amount"] == 4_800
    assert event["actor"] == "StablePlayer"
    assert event["actor_seat"] == 3
    assert event["identity_resolution_source"] == (
        "AUTHORITATIVE_CURRENT_EPOCH_ROSTER"
    )
    assert event["effective_identity_source"] == (
        "HAND_START_SNAPSHOT_FROZEN_ROSTER"
    )


def test_actor_seat_without_snapshot_identity_does_not_create_actor() -> None:
    event = {
        "event_type": "raises_to",
        "nick_raw": "UnprovenPlayer",
        "nick_resolved": "UnprovenPlayer",
        "actor_seat": 3,
        "authoritative_epoch_id": "epoch-a",
    }

    projected = HandAggregator._apply_frozen_epoch_actors(
        [event],
        [],
        epoch_production_values={
            "epoch-a": {
                "roster": {2: "DifferentPlayer"},
                "provenance": {},
            }
        },
    )

    assert projected[0].get("actor") is None
    assert projected[0]["actor_seat"] == 3


def test_no_canonical_identity_leaves_raw_actor_unresolved() -> None:
    frame = _frame(
        120,
        "[2:01] @ UnknownActor ypasuneaer 1 250",
        occurrence_id="occ:no-canonical",
        transient_roster={3: ".bad"},
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values={"epoch-a": {"roster": {}}},
    )
    assert frame.table_context.chat_events == []
    assert report["status"] == "applied"
    assert report["recovered_action_occurrences"] == 0


def test_similar_actor_on_other_seat_is_not_merged() -> None:
    frame = _frame(
        120,
        "[2:01] @ PlayerOnee ypasuneaer 1 250",
        occurrence_id="occ:other-seat",
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values={
            "epoch-a": {"roster": {1: "PlayerOne", 2: "PlayerOnes"}}
        },
    )
    assert frame.table_context.chat_events == []
    assert report["unresolved_action_occurrences"] == 1


def test_replacement_epoch_does_not_inherit_historical_actor() -> None:
    old = _frame(
        120,
        "[2:01] @ FirstPlayer ypasuneaer 1 250",
        occurrence_id="occ:old",
    )
    replacement = _frame(
        220,
        "[2:03] @ FirstPlayer ypasuneaer 1 250",
        occurrence_id="occ:stale-after-replacement",
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [old, replacement],
        authoritative_epochs=[
            _epoch("epoch-a", 100, 200),
            _epoch("epoch-b", 200, None),
        ],
        epoch_production_values={
            "epoch-a": {"roster": {4: "FirstPlayer"}},
            "epoch-b": {"roster": {4: "SecondPlayer"}},
        },
    )
    assert len(old.table_context.chat_events) == 1
    assert replacement.table_context.chat_events == []
    assert report["recovered_action_occurrences"] == 1
    assert report["unresolved_action_occurrences"] == 1


def test_expected_actor_is_never_used_as_identity_evidence() -> None:
    frame = _frame(
        120,
        "[2:01] @ UnrelatedActor ypasuneaer 1 250",
        occurrence_id="occ:no-order-inference",
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values={"epoch-a": {"roster": {6: "ExpectedNext"}}},
    )
    assert frame.table_context.chat_events == []
    assert report["unresolved_action_occurrences"] == 1


def test_showdown_words_never_enter_identity_binding_without_action_occurrence() -> None:
    frame = _frame(
        120,
        "[2:01] ПОКАЗЫВАЕТ ФЛЕШ 99%",
        occurrence_id="occ:overlay-text",
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values={"epoch-a": {"roster": {3: "StablePlayer"}}},
    )
    assert frame.table_context.chat_events == []
    assert report["attempted_action_occurrences"] == 0


def test_raw_ante_actor_survives_normalization_and_binds_frozen_seat() -> None:
    frame = _frame(
        120,
        "[1:44] @ kaptblrabho ctasut ante 35 |",
        occurrence_id="occ:raw-ante",
        transient_roster={6: "kaptblrabho"},
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values={
            "epoch-a": {"roster": {6: "kaptblrabho"}}
        },
    )

    assert report["attempted_ante_occurrences"] == 1
    assert report["recovered_ante_occurrences"] == 1
    event = frame.table_context.chat_events[0]
    assert event["event_type"] == "posts_ante"
    assert event["nick_raw"] == "kaptblrabho"
    assert event["nick_resolved"] == "kaptblrabho"
    assert event["actor_seat"] == 6
    assert event["chip_occurrence_id"] == "occ:raw-ante"


def test_frozen_roster_provenance_alias_binds_to_same_authoritative_seat() -> None:
    frame = _frame(
        120,
        "[1:44] @ SourceAlias crasut ante 35",
        occurrence_id="occ:provenance-alias",
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values={
            "epoch-a": {
                "roster": {2: "FrozenName"},
                "provenance": {
                    2: {
                        "api": {"nickname": "SourceAlias"},
                        "effective": {
                            "occupied": True,
                            "nickname": "FrozenName",
                        },
                    }
                },
            }
        },
    )

    assert report["recovered_ante_occurrences"] == 1
    event = frame.table_context.chat_events[0]
    assert event["nick_raw"] == "SourceAlias"
    assert event["nick_resolved"] == "FrozenName"
    assert event["actor_seat"] == 2


def test_ambiguous_raw_ante_alias_remains_unresolved_without_seat_guess() -> None:
    frame = _frame(
        120,
        "[1:44] @ SharedAlias crasut ante 35",
        occurrence_id="occ:ambiguous-ante",
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values={
            "epoch-a": {
                "roster": {1: "First", 2: "Second"},
                "provenance": {
                    1: {"api": {"nickname": "SharedAlias"}},
                    2: {"local": {"nickname": "SharedAlias"}},
                },
            }
        },
    )

    assert frame.table_context.chat_events == []
    assert report["unresolved_ante_occurrences"] == 1
    assert report["rejection_reasons"] == {
        "competing_resolved_identity_candidates": 1
    }


def test_missing_raw_ante_actor_is_not_filled_from_only_pending_player() -> None:
    frame = _frame(
        120,
        "[1:44] crasut ante 35",
        occurrence_id="occ:no-actor-ante",
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values={"epoch-a": {"roster": {1: "OnlyPlayer"}}},
    )

    assert frame.table_context.chat_events == []
    assert report["recovered_ante_occurrences"] == 0


def test_blind_occurrence_is_out_of_scope_for_ante_identity_fix() -> None:
    frame = _frame(
        120,
        "[1:44] @ BlindPlayer crasut 6onbwoii 6naiing 300 |",
        occurrence_id="occ:blind-duplicate",
    )
    report = HandAggregator()._bind_action_occurrences_to_epoch_identity(
        [frame],
        authoritative_epochs=[_epoch("epoch-a", 100, 200)],
        epoch_production_values={"epoch-a": {"roster": {3: "BlindPlayer"}}},
    )

    assert frame.table_context.chat_events == []
    assert report["attempted_ante_occurrences"] == 0


def test_repeated_ante_reconstruction_is_deterministic_and_idempotent() -> None:
    frame = _frame(
        120,
        "[1:44] @ StablePlayer crasut ante 35",
        occurrence_id="occ:stable-ante",
    )
    aggregator = HandAggregator()
    kwargs = {
        "authoritative_epochs": [_epoch("epoch-a", 100, 200)],
        "epoch_production_values": {
            "epoch-a": {"roster": {3: "StablePlayer"}}
        },
    }

    first = aggregator._bind_action_occurrences_to_epoch_identity([frame], **kwargs)
    first_event = dict(frame.table_context.chat_events[0])
    second = aggregator._bind_action_occurrences_to_epoch_identity([frame], **kwargs)

    assert first["recovered_ante_occurrences"] == 1
    assert second["upgraded_existing_occurrences"] == 1
    assert frame.table_context.chat_events == [first_event]
    assert first_event["chip_occurrence_id"] == "occ:stable-ante"

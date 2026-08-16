"""Required shadow HandTracker/HandEpoch identity and lifecycle cases."""

from __future__ import annotations

from typing import Iterable

import pytest

from app.event_core import (
    BoundaryConfidence,
    HandBoundaryReason,
    HandEpochStatus,
    HandEvidence,
    HandTracker,
    MembershipRelationship,
    MessageOccurrenceBuilder,
    Observation,
    ObservationSource,
    SourceIdentity,
    TableIdentity,
    create_message_observation,
    create_source_identity,
    create_table_identity,
)
from app.models.frame_record import FrameResult
from app.pipeline.hand_pipeline import HandPipeline


def _source(key: str = "hand-tracker:test") -> SourceIdentity:
    return create_source_identity(stable_key=key, source_kind="synthetic")


def _table(source: SourceIdentity, slot: int = 0) -> TableIdentity:
    return create_table_identity(
        source,
        table_slot=slot,
        layout_profile="hand-tracker-test-layout",
    )


def _observation(
    source: SourceIdentity,
    table: TableIdentity,
    *,
    frame: int,
    text: str,
    visibility_break_before: bool = False,
):
    observation = Observation(
        source_id=source.source_id,
        table_id=table.table_id,
        frame_index=frame,
        video_time_ms=frame * 100,
        source=ObservationSource.MANUAL,
        kind="text",
        raw_value=text,
        normalized_value=text,
        extractor_version="hand-tracker-test-v1",
        normalizer_version="hand-tracker-test-v1",
        semantic_hint="dealer_chat_message",
    )
    return create_message_observation(
        observation,
        normalized_text=text,
        visibility_break_before=visibility_break_before,
    )


def _evidence_stream(
    source: SourceIdentity,
    table: TableIdentity,
    rows: Iterable[tuple[int, str, str, str | None]],
) -> tuple[HandEvidence, ...]:
    row_list = list(rows)
    observations = [
        _observation(source, table, frame=frame, text=text)
        for frame, text, _, _ in row_list
    ]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(observations)
    semantics = {frame: (event_type, actor) for frame, _, event_type, actor in row_list}
    return tuple(
        HandEvidence(
            occurrence=occurrence,
            event_type=semantics[occurrence.first_absolute_frame_index][0],
            actor=semantics[occurrence.first_absolute_frame_index][1],
        )
        for occurrence in occurrences
    )


def _track(
    source: SourceIdentity,
    table: TableIdentity,
    rows: Iterable[tuple[int, str, str, str | None]],
):
    tracker = HandTracker(table)
    tracker.track(_evidence_stream(source, table, rows))
    return tracker


def _signature_evidence(source, table, rows):
    observations = [
        _observation(source, table, frame=frame, text=text)
        for frame, text, _event_type, _actor, _amount in rows
    ]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id, table_id=table.table_id
    ).build(observations)
    semantics = {
        (frame, text): (event_type, actor, amount)
        for frame, text, event_type, actor, amount in rows
    }
    return tuple(
        HandEvidence(
            occurrence=occurrence,
            event_type=semantics[(occurrence.first_absolute_frame_index, occurrence.normalized_text)][0],
            actor=semantics[(occurrence.first_absolute_frame_index, occurrence.normalized_text)][1],
            amount=semantics[(occurrence.first_absolute_frame_index, occurrence.normalized_text)][2],
        )
        for occurrence in occurrences
    )


def _stable_signature_evidence(source, table, rows):
    """Build blind evidence with production-like raw/canonical/seat identity."""

    observations = [
        _observation(source, table, frame=frame, text=text)
        for frame, text, *_rest in rows
    ]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id, table_id=table.table_id
    ).build(observations)
    semantics = {
        (frame, text): (event_type, raw, canonical, seat, amount, trusted)
        for frame, text, event_type, raw, canonical, seat, amount, trusted in rows
    }
    evidence = []
    for occurrence in occurrences:
        event_type, raw, canonical, seat, amount, trusted = semantics[
            (occurrence.first_absolute_frame_index, occurrence.normalized_text)
        ]
        evidence.append(
            HandEvidence(
                occurrence=occurrence,
                event_type=event_type,
                actor=canonical or raw,
                raw_actor=raw,
                canonical_actor=canonical,
                actor_seat=seat,
                stable_identity_key=(
                    f"seat:{seat}" if trusted and seat is not None else None
                ),
                identity_resolution_confidence=0.94 if trusted else 0.35,
                identity_resolution_source=(
                    "roster_constrained" if trusted else "roster_unresolved"
                ),
                identity_trusted=trusted,
                amount=amount,
            )
        )
    return tuple(evidence)


def test_identity_a_same_sb_seat_with_ocr_variant_is_one_epoch() -> None:
    source = _source("identity:a")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_stable_signature_evidence(source, table, [
        (0, "sb variant 1", "posts_small_blind", "ibra0Sru", "Player5", 5, 1250, True),
        (0, "bb stable 1", "posts_big_blind", "villain", "Player6", 6, 2500, True),
        (2, "sb variant 2", "posts_small_blind", "ibraO5ru", "Player5", 5, 1250, True),
        (2, "bb stable 2", "posts_big_blind", "villain", "Player6", 6, 2500, True),
    ]))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 1
    assert debug["blind_signature_log"][-1]["decision"] == "SAME"
    assert debug["blind_signature_log"][-1]["sb_raw_actor"] == "ibraO5ru"
    assert debug["blind_signature_counters"]["blind_signature_identity_normalized_same"] == 1


def test_identity_b_three_ocr_variants_share_one_stable_signature() -> None:
    source = _source("identity:b")
    table = _table(source)
    tracker = HandTracker(table)
    rows = []
    for frame, raw in enumerate(("ibra0Sru", "ibraO5ru", "ibra05ru")):
        rows.extend([
            (frame, f"sb {raw}", "posts_small_blind", raw, "Player5", 5, 1250, True),
            (frame, f"bb {raw}", "posts_big_blind", "other", "Player6", 6, 2500, True),
        ])
    tracker.track(_stable_signature_evidence(source, table, rows))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 1
    assert [row["decision"] for row in debug["blind_signature_log"]] == [
        "CHANGED", "SAME", "SAME"
    ]


def test_identity_c_real_blind_rotation_creates_new_epoch() -> None:
    source = _source("identity:c")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_stable_signature_evidence(source, table, [
        (0, "old sb", "posts_small_blind", "P3", "P3", 3, 1250, True),
        (0, "old bb", "posts_big_blind", "P4", "P4", 4, 2500, True),
        (1, "action", "raises_to", "P1", "P1", 1, 5000, True),
        (2, "new sb", "posts_small_blind", "P4", "P4", 4, 1250, True),
        (2, "new bb", "posts_big_blind", "P5", "P5", 5, 2500, True),
    ]))
    assert len(tracker.epochs(table.table_id)) == 2


def test_identity_d_similar_distinct_players_are_not_globally_merged() -> None:
    source = _source("identity:d")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_stable_signature_evidence(source, table, [
        (0, "old sb", "posts_small_blind", "ibra05ruP", "ibra05ruP", 5, 1250, True),
        (0, "old bb", "posts_big_blind", "villain", "villain", 7, 2500, True),
        (1, "action", "calls", "P1", "P1", 1, 2500, True),
        (2, "new sb", "posts_small_blind", "ibra05ruQ", "ibra05ruQ", 6, 1250, True),
        (2, "new bb", "posts_big_blind", "villain", "villain", 7, 2500, True),
    ]))
    assert len(tracker.epochs(table.table_id)) == 2


def test_identity_e_unresolved_actor_holds_trusted_cache() -> None:
    source = _source("identity:e")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_stable_signature_evidence(source, table, [
        (0, "trusted sb", "posts_small_blind", "ibra0Sru", "Player5", 5, 1250, True),
        (0, "trusted bb", "posts_big_blind", "villain", "Player6", 6, 2500, True),
        (1, "action", "calls", "P1", "P1", 1, 2500, True),
        (2, "bad sb", "posts_small_blind", "ibr???", None, None, 1250, False),
        (2, "same bb", "posts_big_blind", "villain", "Player6", 6, 2500, True),
    ]))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 1
    assert debug["blind_signature_log"][-1]["decision"] == "HOLD_AMBIGUOUS"
    assert debug["blind_signature_log"][-1]["cache_after"] == {
        "type": "SB_BB", "sb_actor": "seat:5", "sb_amount": 1250,
        "bb_actor": "seat:6", "bb_amount": 2500,
    }


def test_identity_f_bb_only_ocr_variants_keep_one_boundary() -> None:
    source = _source("identity:f")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_stable_signature_evidence(source, table, [
        (0, "old sb", "posts_small_blind", "P2", "P2", 2, 3000, True),
        (0, "old bb", "posts_big_blind", "P3", "P3", 3, 6000, True),
        (1, "action", "raises_to", "P1", "P1", 1, 12000, True),
        (2, "result", "winner", "P1", "P1", 1, None, True),
        (3, "ante a", "posts_ante", "P1", "P1", 1, 750, True),
        (3, "ante b", "posts_ante", "P4", "P4", 4, 750, True),
        (3, "bb variant 1", "posts_big_blind", "ibra0Sru", "Player5", 5, 6000, True),
        (5, "bb variant 2", "posts_big_blind", "ibraO5ru", "Player5", 5, 6000, True),
        (6, "bb variant 3", "posts_big_blind", "ibra05ru", "Player5", 5, 6000, True),
    ]))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 2
    assert debug["blind_signature_counters"]["blind_signature_bb_only_accepted"] == 1
    assert debug["blind_signature_counters"]["blind_signature_same_as_cache"] == 2


def test_identity_g_fresh_bb_only_cycle_with_new_seat_creates_epoch() -> None:
    source = _source("identity:g")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_stable_signature_evidence(source, table, [
        (0, "old sb", "posts_small_blind", "P2", "P2", 2, 3000, True),
        (0, "old bb", "posts_big_blind", "P3", "P3", 3, 6000, True),
        (1, "old result", "winner", "P1", "P1", 1, None, True),
        (2, "ante a", "posts_ante", "P1", "P1", 1, 750, True),
        (2, "ante b", "posts_ante", "P4", "P4", 4, 750, True),
        (2, "bb only first", "posts_big_blind", "P5", "P5", 5, 6000, True),
        (3, "second result", "winner", "P5", "P5", 5, None, True),
        (4, "fresh ante a", "posts_ante", "P1", "P1", 1, 750, True),
        (4, "fresh ante b", "posts_ante", "P6", "P6", 6, 750, True),
        (4, "bb only next", "posts_big_blind", "P6", "P6", 6, 6000, True),
    ]))
    assert len(tracker.epochs(table.table_id)) == 3


def test_identity_h_replay_with_raw_change_does_not_mutate_signature() -> None:
    source = _source("identity:h")
    table = _table(source)
    observations = [
        _observation(source, table, frame=0, text="sb block"),
        _observation(source, table, frame=0, text="bb block"),
        _observation(
            source, table, frame=20, text="bb block", visibility_break_before=True
        ),
    ]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id, table_id=table.table_id
    ).build(observations)
    tracker = HandTracker(table)
    for occurrence in occurrences:
        is_sb = occurrence.normalized_text == "sb block"
        tracker.observe(HandEvidence(
            occurrence=occurrence,
            event_type="posts_small_blind" if is_sb else "posts_big_blind",
            actor="Player5" if not is_sb else "Player4",
            raw_actor=(
                "ibraO5ru" if occurrence.first_absolute_frame_index == 20
                else ("ibra0Sru" if not is_sb else "small")
            ),
            canonical_actor="Player5" if not is_sb else "Player4",
            actor_seat=5 if not is_sb else 4,
            stable_identity_key="seat:5" if not is_sb else "seat:4",
            identity_trusted=True,
            amount=2500 if not is_sb else 1250,
        ))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 1
    assert debug["blind_signature_log"][-1]["decision"] == "REPLAY"
    assert debug["blind_signature_counters"]["blind_signature_replay_suppressed"] == 1


def test_same_blind_roles_with_amount_only_ocr_drift_do_not_open_epoch() -> None:
    source = _source("identity:blind-amount-drift")
    table = _table(source)
    observations = [
        _observation(source, table, frame=0, text="P4 small blind 1250"),
        _observation(source, table, frame=0, text="P5 big blind 2500"),
        _observation(source, table, frame=1, text="dealer flop"),
        _observation(source, table, frame=20, text="P4 small blind 250"),
        _observation(
            source,
            table,
            frame=20,
            text="P5 big blind 2500",
            visibility_break_before=True,
        ),
    ]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(observations)
    semantics = {
        "P4 small blind 1250": ("posts_small_blind", "P4", 1250),
        "P5 big blind 2500": ("posts_big_blind", "P5", 2500),
        "dealer flop": ("street_flop", None, None),
        "P4 small blind 250": ("posts_small_blind", "P4", 250),
    }
    tracker = HandTracker(table)
    tracker.track(
        HandEvidence(
            occurrence=occurrence,
            event_type=semantics[occurrence.normalized_text][0],
            actor=semantics[occurrence.normalized_text][1],
            amount=semantics[occurrence.normalized_text][2],
        )
        for occurrence in occurrences
    )

    assert len(tracker.epochs(table.table_id)) == 1
    debug = tracker.debug_payload(table.table_id)
    assert debug["blind_signature_counters"]["blind_signature_hold_ambiguous"] == 1


def test_identity_i_same_canonical_name_at_new_seat_is_structural_change() -> None:
    source = _source("identity:i")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_stable_signature_evidence(source, table, [
        (0, "old sb", "posts_small_blind", "same", "SamePlayer", 5, 1250, True),
        (0, "old bb", "posts_big_blind", "other", "Other", 6, 2500, True),
        (1, "action", "raises_to", "P1", "P1", 1, 5000, True),
        (2, "new sb", "posts_small_blind", "same", "SamePlayer", 7, 1250, True),
        (2, "new bb", "posts_big_blind", "other", "Other", 6, 2500, True),
    ]))
    assert len(tracker.epochs(table.table_id)) == 2


@pytest.mark.parametrize("raw_actor", ["ibra0Sru", "ibraO5ru", "ibra05ru"])
def test_shadow_classifier_resolves_smoke02_variants_to_same_roster_seat(
    raw_actor: str,
) -> None:
    source = _source(f"identity:resolver:{raw_actor}")
    table = _table(source)
    text = f"[23:05]@ {raw_actor} ctasut Gonbwoi 6naiing 2500 |"
    occurrence = MessageOccurrenceBuilder(
        source_id=source.source_id, table_id=table.table_id
    ).build([_observation(source, table, frame=40, text=text)])[0]
    evidence = HandPipeline._classify_shadow_occurrence(
        occurrence,
        seat_map={
            1: "zwing79", 2: "easybro", 3: "damir6635", 4: "veteran51",
            5: "igOSUMaxme", 6: "ibra05ruP", 7: "linkinil", 8: "bsstxt",
        },
    )
    assert evidence.raw_actor == raw_actor
    assert evidence.canonical_actor == "ibra05ruP"
    assert evidence.actor_seat == 6
    assert evidence.blind_identity_key() == "seat:6"
    assert evidence.identity_trusted is True


def test_shadow_classifier_holds_when_two_similar_roster_players_both_match() -> None:
    source = _source("identity:resolver:ambiguous")
    table = _table(source)
    text = "[23:05]@ ibra05ru ctasut Gonbwoi 6naiing 2500 |"
    occurrence = MessageOccurrenceBuilder(
        source_id=source.source_id, table_id=table.table_id
    ).build([_observation(source, table, frame=40, text=text)])[0]
    evidence = HandPipeline._classify_shadow_occurrence(
        occurrence,
        seat_map={5: "ibra05ruP", 6: "ibra05ruQ"},
    )
    assert evidence.identity_resolution_source == "roster_ambiguous_or_unresolved"
    assert evidence.identity_trusted is False
    assert evidence.blind_identity_key() is None


def test_blind_signature_repeated_pair_creates_one_boundary() -> None:
    source = _source("signature:same")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, [
        (0, "Seat3 SB 500 first", "posts_small_blind", "Seat3", 500),
        (0, "Seat4 BB 1000 first", "posts_big_blind", "Seat4", 1000),
        (2, "Seat3 SB 500 replay", "posts_small_blind", "Seat3", 500),
        (2, "Seat4 BB 1000 replay", "posts_big_blind", "Seat4", 1000),
    ]))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 1
    assert debug["blind_signature_counters"]["blind_signature_same_as_cache"] == 1
    assert debug["blind_signature_counters"]["hand_boundaries_created_from_signature"] == 1


@pytest.mark.parametrize("second", [
    ("Seat4", 500, "Seat5", 1000),
    ("Seat3", 1000, "Seat4", 2000),
])
def test_blind_signature_change_creates_new_hand(second) -> None:
    source = _source(f"signature:change:{second}")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, [
        (0, "Seat3 SB 500", "posts_small_blind", "Seat3", 500),
        (0, "Seat4 BB 1000", "posts_big_blind", "Seat4", 1000),
        (1, "action", "raises_to", "Seat1", 2500),
        (2, "new SB", "posts_small_blind", second[0], second[1]),
        (2, "new BB", "posts_big_blind", second[2], second[3]),
    ]))
    assert len(tracker.epochs(table.table_id)) == 2
    assert tracker.debug_payload(table.table_id)["blind_signature_counters"]["blind_signature_changed"] == 2


def test_incomplete_blind_observation_preserves_signature() -> None:
    source = _source("signature:incomplete")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, [
        (0, "Seat3 SB 500", "posts_small_blind", "Seat3", 500),
        (0, "Seat4 BB 1000", "posts_big_blind", "Seat4", 1000),
        (1, "action", "calls", "Seat1", 1000),
        (2, "Seat3 SB only", "posts_small_blind", "Seat3", 500),
    ]))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 1
    assert debug["blind_signature_log"][-1]["cache_after"] == {
        "type": "SB_BB", "sb_actor": "Seat3", "sb_amount": 500,
        "bb_actor": "Seat4", "bb_amount": 1000,
    }


def test_latest_complete_blind_pair_on_frame_wins_and_replays_do_not_split() -> None:
    source = _source("signature:bottom")
    table = _table(source)
    tracker = HandTracker(table)
    rows = [
        (0, "old SB", "posts_small_blind", "Seat3", 500),
        (0, "old BB", "posts_big_blind", "Seat4", 1000),
        (0, "latest SB", "posts_small_blind", "Seat4", 500),
        (0, "latest BB", "posts_big_blind", "Seat5", 1000),
        (2, "old SB replay", "posts_small_blind", "Seat3", 500),
        (2, "old BB replay", "posts_big_blind", "Seat4", 1000),
        (2, "latest SB replay", "posts_small_blind", "Seat4", 500),
        (2, "latest BB replay", "posts_big_blind", "Seat5", 1000),
    ]
    tracker.track(_signature_evidence(source, table, rows))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 1
    assert debug["blind_signature_log"][0]["cache_after"] == {
        "type": "SB_BB", "sb_actor": "Seat4", "sb_amount": 500,
        "bb_actor": "Seat5", "bb_amount": 1000,
    }
    assert debug["blind_signature_counters"]["blind_signature_same_as_cache"] == 1


def _initial_hand_rows():
    return [
        (0, "old SB", "posts_small_blind", "Seat2", 3000),
        (0, "old BB", "posts_big_blind", "Seat3", 6000),
        (1, "old action", "raises_to", "Seat1", 12000),
        (2, "old result", "collected_main_pot", "Seat1", 18000),
    ]


def test_valid_bb_only_after_new_ante_cycle_creates_one_boundary() -> None:
    source, table = _source("signature:bb-only"), None
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, _initial_hand_rows() + [
        (3, "new ante A", "posts_ante", "Seat1", 750),
        (3, "new ante B", "posts_ante", "Seat4", 750),
        (3, "new BB only", "posts_big_blind", "Seat4", 6000),
    ]))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 2
    assert debug["blind_signature_log"][-1]["signature_type"] == "BB_ONLY"
    assert debug["blind_signature_counters"]["blind_signature_bb_only_accepted"] == 1


def test_bb_only_replay_is_same_and_does_not_split() -> None:
    source, table = _source("signature:bb-only-replay"), None
    table = _table(source)
    tracker = HandTracker(table)
    rows = _initial_hand_rows() + [
        (3, "new ante A", "posts_ante", "Seat1", 750),
        (3, "new ante B", "posts_ante", "Seat4", 750),
        (3, "new BB only", "posts_big_blind", "Seat4", 6000),
    ] + [
        (frame, f"same BB replay {frame}", "posts_big_blind", "Seat4", 6000)
        for frame in range(5, 15)
    ]
    tracker.track(_signature_evidence(source, table, rows))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 2
    assert debug["blind_signature_counters"]["blind_signature_bb_only_accepted"] == 1
    assert debug["blind_signature_counters"]["blind_signature_same_as_cache"] == 10


def test_isolated_bb_without_new_ante_cycle_is_not_bb_only() -> None:
    source, table = _source("signature:isolated-bb"), None
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, _initial_hand_rows() + [
        (4, "isolated BB", "posts_big_blind", "Seat4", 6000),
    ]))
    assert len(tracker.epochs(table.table_id)) == 1
    assert tracker.debug_payload(table.table_id)["blind_signature_counters"]["blind_signature_bb_only_accepted"] == 0


def test_old_ante_from_previous_frame_does_not_enable_bb_only() -> None:
    source, table = _source("signature:stale-ante"), None
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, _initial_hand_rows() + [
        (3, "new ante A", "posts_ante", "Seat1", 750),
        (3, "new ante B", "posts_ante", "Seat4", 750),
        (4, "later isolated BB", "posts_big_blind", "Seat4", 6000),
    ]))
    assert len(tracker.epochs(table.table_id)) == 1
    assert tracker.debug_payload(table.table_id)["blind_signature_counters"]["blind_signature_bb_only_accepted"] == 0


def test_old_chat_timestamp_does_not_enable_bb_only_reclassification() -> None:
    source = _source("signature:old-chat-timestamp")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, [
        (0, "[17:42] old SB", "posts_small_blind", "Seat3", 3000),
        (0, "[17:42] old BB", "posts_big_blind", "Seat4", 6000),
        (1, "action", "raises_to", "Seat1", 12000),
        (2, "winner", "winner", "Seat1", None),
        (3, "[17:42] old ante replay", "posts_ante", "Seat1", 750),
        (3, "[17:42] old BB replay", "posts_big_blind", "Seat4", 6000),
    ]))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 1
    assert debug["blind_signature_counters"]["blind_signature_bb_only_accepted"] == 0


def test_new_chat_timestamp_allows_bb_only_cycle() -> None:
    source = _source("signature:new-chat-timestamp")
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, [
        (0, "[17:42] old SB", "posts_small_blind", "Seat3", 3000),
        (0, "[17:42] old BB", "posts_big_blind", "Seat4", 6000),
        (1, "action", "raises_to", "Seat1", 12000),
        (2, "winner", "winner", "Seat1", None),
        (3, "[17:47] new ante", "posts_ante", "Seat1", 750),
        (3, "[17:47] new BB", "posts_big_blind", "Seat4", 6000),
    ]))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 2
    assert debug["blind_signature_counters"]["blind_signature_bb_only_accepted"] == 1


def test_normal_pair_after_insufficient_partial_bb_creates_only_normal_hand() -> None:
    source, table = _source("signature:partial-then-normal"), None
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, _initial_hand_rows() + [
        (3, "only one ante", "posts_ante", "Seat1", 750),
        (4, "partial BB", "posts_big_blind", "Seat4", 6000),
        (5, "normal SB", "posts_small_blind", "Seat3", 3000),
        (5, "normal BB", "posts_big_blind", "Seat4", 6000),
    ]))
    debug = tracker.debug_payload(table.table_id)
    assert len(tracker.epochs(table.table_id)) == 2
    assert debug["blind_signature_log"][-1]["signature_type"] == "SB_BB"
    assert debug["blind_signature_counters"]["blind_signature_bb_only_accepted"] == 0


def test_legit_bb_only_then_next_normal_hand() -> None:
    source, table = _source("signature:bb-only-then-normal"), None
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, _initial_hand_rows() + [
        (3, "ante A", "posts_ante", "Seat1", 750),
        (3, "ante B", "posts_ante", "Seat4", 750),
        (3, "BB only", "posts_big_blind", "Seat4", 6000),
        (5, "second result", "collected_main_pot", "Seat4", 6000),
        (6, "next ante A", "posts_ante", "Seat1", 750),
        (6, "next ante B", "posts_ante", "Seat5", 750),
        (7, "next SB", "posts_small_blind", "Seat5", 3000),
        (7, "next BB", "posts_big_blind", "Seat6", 6000),
    ]))
    assert len(tracker.epochs(table.table_id)) == 3
    assert [row["signature_type"] for row in tracker.debug_payload(table.table_id)["blind_signature_log"] if row["decision"] == "CHANGED"] == ["SB_BB", "BB_ONLY", "SB_BB"]


def test_bb_only_does_not_require_player_rotation() -> None:
    source, table = _source("signature:bb-only-no-rotation"), None
    table = _table(source)
    tracker = HandTracker(table)
    tracker.track(_signature_evidence(source, table, _initial_hand_rows() + [
        (3, "ante survivor A", "posts_ante", "Seat1", 750),
        (3, "ante survivor B", "posts_ante", "Seat7", 750),
        (3, "non rotating BB", "posts_big_blind", "Seat7", 6000),
    ]))
    assert len(tracker.epochs(table.table_id)) == 2
    assert tracker.debug_payload(table.table_id)["blind_signature_log"][-1]["bb_actor"] == "Seat7"


def test_case_a_normal_two_hands() -> None:
    source, table = _source(), None
    table = _table(source)
    tracker = _track(
        source,
        table,
        [
            (0, "A ante 10", "posts_ante", "A"),
            (1, "B small blind 50", "posts_small_blind", "B"),
            (2, "C big blind 100", "posts_big_blind", "C"),
            (3, "A raises 250", "raises_to", "A"),
            (4, "A collected 500", "collected_main_pot", "A"),
            (5, "A ante 10 hand two", "posts_ante", "A"),
            (6, "B small blind 50 hand two", "posts_small_blind", "B"),
            (7, "C big blind 100 hand two", "posts_big_blind", "C"),
            (8, "A folds hand two", "folds", "A"),
        ],
    )

    epochs = tracker.epochs(table.table_id)
    assert len(epochs) == 2
    assert epochs[0].status is HandEpochStatus.CLOSED
    assert epochs[1].status is HandEpochStatus.OPEN
    assert epochs[0].epoch_id != epochs[1].epoch_id
    assert HandBoundaryReason.EXPLICIT_RESULT in {
        row.reason for row in epochs[0].end_evidence
    }


def test_case_b_repeated_frames_are_one_occurrence_and_one_epoch() -> None:
    source = _source("hand-tracker:repeated")
    table = _table(source)
    messages = [
        _observation(source, table, frame=frame, text="A raises 200")
        for frame in (100, 101, 102)
    ]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(messages)
    tracker = HandTracker(table)
    tracker.track([HandEvidence(occurrence=occurrences[0], event_type="raises_to", actor="A")])

    assert len(occurrences) == 1
    assert len(tracker.epochs(table.table_id)) == 1
    assert len(tracker.epochs(table.table_id)[0].occurrence_refs) == 1


def test_case_c_chunk_overlap_keeps_epoch_identity_and_membership() -> None:
    source = _source("hand-tracker:overlap")
    table = _table(source)
    original = [
        _observation(source, table, frame=0, text="A small blind"),
        _observation(source, table, frame=1, text="B big blind"),
        _observation(source, table, frame=2, text="A raises"),
        _observation(source, table, frame=3, text="A collected"),
        _observation(source, table, frame=4, text="A small blind next"),
    ]
    whole_occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(original)
    overlap_occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build([original[0], original[1], original[2], original[2], original[3], original[3], original[4]])
    event_types = {
        0: "posts_small_blind",
        1: "posts_big_blind",
        2: "raises_to",
        3: "collected_main_pot",
        4: "posts_small_blind",
    }

    def run(occurrences):
        tracker = HandTracker(table)
        tracker.track(
            HandEvidence(
                occurrence=row,
                event_type=event_types[row.first_absolute_frame_index],
            )
            for row in occurrences
        )
        return tracker.snapshot(table.table_id)

    whole = run(whole_occurrences)
    overlap = run(overlap_occurrences)
    assert [row.epoch_id for row in whole.epochs] == [row.epoch_id for row in overlap.epochs]
    assert [row.occurrence_refs for row in whole.epochs] == [row.occurrence_refs for row in overlap.epochs]


def test_partial_occurrence_groups_with_shared_absolute_evidence_do_not_split() -> None:
    source = _source("hand-tracker:partial-overlap-groups")
    table = _table(source)
    observations = [
        _observation(source, table, frame=100, text="A raises 200"),
        _observation(source, table, frame=101, text="A raises 200"),
        _observation(source, table, frame=102, text="A raises 200"),
    ]
    builder = MessageOccurrenceBuilder(source_id=source.source_id, table_id=table.table_id)
    left = builder.build(observations[:2])[0]
    right = builder.build(observations[1:])[0]
    assert left.message_occurrence_id != right.message_occurrence_id
    assert set(left.source_observation_refs) & set(right.source_observation_refs)

    tracker = HandTracker(table)
    tracker.track(
        [
            HandEvidence(occurrence=left, event_type="raises_to", actor="A"),
            HandEvidence(occurrence=right, event_type="raises_to", actor="A"),
        ]
    )

    assert len(tracker.epochs(table.table_id)) == 1
    assert tracker.snapshot(table.table_id).occurrence_membership[-1].relationship is MembershipRelationship.OVERLAP_DUPLICATE


def test_case_d_range_start_mid_hand_creates_partial_then_normal_epoch() -> None:
    source = _source("hand-tracker:partial")
    table = _table(source)
    tracker = _track(
        source,
        table,
        [
            (10, "A calls 100", "calls", "A"),
            (11, "B collected", "collected_main_pot", "B"),
            (12, "A small blind next", "posts_small_blind", "A"),
            (13, "B big blind next", "posts_big_blind", "B"),
        ],
    )
    first, second = tracker.epochs(table.table_id)
    assert first.start_boundary.partial is True
    assert first.confidence is BoundaryConfidence.AMBIGUOUS
    assert first.start_evidence[0].reason is HandBoundaryReason.PARTIAL_STREAM_START
    assert first.status is HandEpochStatus.CLOSED
    assert second.start_boundary.partial is False


def test_case_e_missing_winner_uses_complete_next_forced_cycle() -> None:
    source = _source("hand-tracker:missing-winner")
    table = _table(source)
    tracker = _track(
        source,
        table,
        [
            (0, "A small blind", "posts_small_blind", "A"),
            (1, "B big blind", "posts_big_blind", "B"),
            (2, "A raises", "raises_to", "A"),
            (10, "A small blind", "posts_small_blind", "A"),
            (11, "B big blind", "posts_big_blind", "B"),
            (12, "A raises", "raises_to", "A"),
        ],
    )
    first, second = tracker.epochs(table.table_id)
    assert first.status is HandEpochStatus.CLOSED
    assert first.end_evidence[-1].reason is HandBoundaryReason.NEXT_HAND_START
    assert second.confidence is BoundaryConfidence.DERIVED
    assert second.start_evidence[0].reason is HandBoundaryReason.FORCED_BET_CYCLE


def test_case_f_incomplete_forced_prefix_uses_remaining_structure() -> None:
    source = _source("hand-tracker:incomplete-prefix")
    table = _table(source)
    tracker = _track(
        source,
        table,
        [
            (0, "A small blind old", "posts_small_blind", "A"),
            (1, "B big blind old", "posts_big_blind", "B"),
            (2, "A calls old", "calls", "A"),
            (20, "B big blind only", "posts_big_blind", "B"),
            (21, "A raises after missing sb", "raises_to", "A"),
        ],
    )
    epochs = tracker.epochs(table.table_id)
    assert len(epochs) == 2
    assert epochs[1].start_evidence[0].reason is HandBoundaryReason.INCOMPLETE_FORCED_BET_PREFIX
    assert epochs[1].confidence is BoundaryConfidence.DERIVED


def test_case_g_identical_consecutive_hands_do_not_false_merge() -> None:
    source = _source("hand-tracker:identical")
    table = _table(source)
    # Same textual events recur outside visual-continuity distance.  Occurrence
    # replay status remains only a candidate; structural chronology wins.
    tracker = _track(
        source,
        table,
        [
            (0, "A small blind 50", "posts_small_blind", "A"),
            (1, "B big blind 100", "posts_big_blind", "B"),
            (2, "A folds", "folds", "A"),
            (3, "B collected 150", "collected_main_pot", "B"),
            (20, "A small blind 50", "posts_small_blind", "A"),
            (21, "B big blind 100", "posts_big_blind", "B"),
            (22, "A folds", "folds", "A"),
            (23, "B collected 150", "collected_main_pot", "B"),
        ],
    )
    epochs = tracker.epochs(table.table_id)
    assert len(epochs) == 2
    assert epochs[0].epoch_id != epochs[1].epoch_id
    assert all(len(epoch.occurrence_refs) == 4 for epoch in epochs)


def test_case_h_ocr_gap_does_not_false_split() -> None:
    source = _source("hand-tracker:gap")
    table = _table(source)
    tracker = _track(
        source,
        table,
        [
            (0, "A small blind", "posts_small_blind", "A"),
            (1, "B big blind", "posts_big_blind", "B"),
            (2, "A raises", "raises_to", "A"),
            (200, "B calls after OCR gap", "calls", "B"),
        ],
    )
    assert len(tracker.epochs(table.table_id)) == 1


def test_confirmed_table_anchor_with_board_and_pot_reset_is_explainable_boundary() -> None:
    source = _source("hand-tracker:table-anchor")
    table = _table(source)
    evidence = _evidence_stream(
        source,
        table,
        [
            (0, "A raises", "raises_to", "A"),
            (10, "new table snapshot", "unknown", None),
        ],
    )
    anchored = evidence[1].model_copy(
        update={"strong_table_anchor": True, "board_reset": True, "pot_reset": True}
    )
    tracker = HandTracker(table)
    tracker.track([evidence[0], anchored])

    epochs = tracker.epochs(table.table_id)
    assert len(epochs) == 2
    assert epochs[1].confidence is BoundaryConfidence.CONFIRMED
    assert {row.reason for row in epochs[1].start_evidence} == {
        HandBoundaryReason.STRONG_TABLE_ANCHOR,
        HandBoundaryReason.BOARD_RESET,
        HandBoundaryReason.POT_RESET,
    }


def test_case_i_table_state_isolation_for_interleaved_evidence() -> None:
    source = _source("hand-tracker:tables")
    table_a, table_b = _table(source, 0), _table(source, 1)
    evidence_a = _evidence_stream(
        source,
        table_a,
        [(0, "A raises", "raises_to", "A"), (2, "A collected", "collected_main_pot", "A")],
    )
    evidence_b = _evidence_stream(
        source,
        table_b,
        [(1, "B calls", "calls", "B"), (3, "B collected", "collected_main_pot", "B")],
    )
    tracker = HandTracker(table_identities=(table_a, table_b))
    tracker.track([evidence_a[0], evidence_b[0], evidence_a[1], evidence_b[1]])

    epoch_a = tracker.epochs(table_a.table_id)[0]
    epoch_b = tracker.epochs(table_b.table_id)[0]
    assert epoch_a.table_identity == table_a
    assert epoch_b.table_identity == table_b
    assert epoch_a.sequence_ordinal == epoch_b.sequence_ordinal == 0
    assert epoch_a.epoch_id != epoch_b.epoch_id


def test_case_j_deterministic_replay_has_same_ids_and_membership() -> None:
    source = _source("hand-tracker:deterministic")
    table = _table(source)
    evidence = _evidence_stream(
        source,
        table,
        [
            (0, "A small blind", "posts_small_blind", "A"),
            (1, "B big blind", "posts_big_blind", "B"),
            (2, "A folds", "folds", "A"),
            (3, "B collected", "collected_main_pot", "B"),
        ],
    )
    first, second = HandTracker(table), HandTracker(table)
    first.track(evidence)
    second.track(evidence)

    assert first.snapshot(table.table_id) == second.snapshot(table.table_id)


def test_replay_candidate_after_new_hand_can_attach_to_original_epoch() -> None:
    source = _source("hand-tracker:replay")
    table = _table(source)
    observations = [
        _observation(source, table, frame=0, text="A raises"),
        _observation(source, table, frame=1, text="B collected"),
        _observation(source, table, frame=10, text="A small blind next"),
        _observation(
            source,
            table,
            frame=20,
            text="B collected",
            visibility_break_before=True,
        ),
    ]
    occurrences = MessageOccurrenceBuilder(
        source_id=source.source_id,
        table_id=table.table_id,
    ).build(observations)
    types = {0: "raises_to", 1: "collected_main_pot", 10: "posts_small_blind", 20: "collected_main_pot"}
    tracker = HandTracker(table)
    tracker.track(
        HandEvidence(occurrence=row, event_type=types[row.first_absolute_frame_index])
        for row in occurrences
    )

    membership = tracker.snapshot(table.table_id).occurrence_membership
    assert len(tracker.epochs(table.table_id)) == 2
    assert membership[-1].relationship is MembershipRelationship.REPLAY
    assert membership[-1].epoch_id == tracker.epochs(table.table_id)[0].epoch_id


def test_hand_epoch_models_are_deeply_immutable_at_the_public_boundary() -> None:
    source = _source("hand-tracker:immutable")
    table = _table(source)
    tracker = _track(source, table, [(0, "A calls", "calls", "A")])
    epoch = tracker.epochs(table.table_id)[0]

    with pytest.raises(Exception):
        epoch.status = HandEpochStatus.CLOSED  # type: ignore[misc]


def test_shadow_pipeline_hook_keeps_production_result_identical() -> None:
    source = _source("hand-tracker:pipeline-shadow")
    table = _table(source)

    def fake_parse(*, image_path: str, frame_index: int) -> FrameResult:
        if frame_index == 0:
            text = "[10:00] hand 1 starts"
            event = {
                "event_type": "hand_start",
                "hand_id": "1",
                "raw_line": text,
                "normalized_line": text,
            }
        else:
            text = "[10:01] A collected main pot 100"
            event = {
                "event_type": "collected_main_pot",
                "nick_resolved": "A",
                "amount": 100,
                "raw_line": text,
                "normalized_line": text,
            }
        return FrameResult(
            parser_meta={
                "frame_index": frame_index,
                "image_path": image_path,
                "parser_version": "shadow-integration-test-v1",
            },
            table_context={
                "chat_raw": text,
                "chat_normalized": text,
                "chat_reconstruction_lines": [text],
                "chat_events": [event],
            },
        )

    control = HandPipeline(use_ocr_stub=True)
    shadow = HandPipeline(
        use_ocr_stub=True,
        shadow_hand_tracking=True,
        shadow_source_identity=source,
        shadow_table_identity=table,
    )
    control.frame_parser.parse = fake_parse  # type: ignore[method-assign]
    shadow.frame_parser.parse = fake_parse  # type: ignore[method-assign]

    control_result = control.parse_hand(["frame-0.png", "frame-1.png"], frame_indices=[0, 1])
    shadow_result = shadow.parse_hand(["frame-0.png", "frame-1.png"], frame_indices=[0, 1])

    shadow_payload = shadow_result.model_dump()
    control_payload = control_result.model_dump()
    (shadow_payload.get("hand") or {}).get("hand_assembly_report", {}).pop("runtime_timing", None)
    (control_payload.get("hand") or {}).get("hand_assembly_report", {}).pop("runtime_timing", None)
    assert shadow_payload == control_payload
    assert shadow.shadow_hand_epoch_debug is not None
    assert shadow.shadow_hand_epoch_debug["status"] == "ok"
    assert shadow.shadow_hand_epoch_debug["message_observations_in_call"] == 2
    assert shadow.shadow_hand_epoch_debug["occurrences_in_call"] == 2
    assert [
        row["first_absolute_frame_index"]
        for row in shadow.shadow_hand_epoch_debug["occurrence_diagnostics"]
    ] == [0, 1]
    assert "epochs" not in shadow_result.model_dump()

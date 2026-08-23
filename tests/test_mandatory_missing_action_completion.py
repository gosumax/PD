from __future__ import annotations

import pytest

from app.pipeline.complete_hand_record import _carry_forward_all_in_lock_streets
from app.poker.primary_betting import (
    _aggressive_settlement_conflicts,
    _recover_ordered_suffix_to_return_aggressor,
    _recover_seat_bound_action,
    apply_primary_betting_reconstruction,
)
from app.poker.primary_ledger_projection import project_primary_ledger_events
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import SemanticType
from app.poker.shadow_validation.reconstruction import (
    ActionEvidence,
    ActionResolutionReason,
    ActionResolutionStatus,
    BettingRoundReconstructionEngine,
    DownstreamConsequence,
)


def _raised_heads_up() -> BettingRound:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "B", 100)
    assert not model.apply(SemanticType.RAISE_TO, "A", 300).contradictions
    return model


def _complete(
    model: BettingRound,
    evidence: dict[str, ActionEvidence],
    consequence: DownstreamConsequence,
    **kwargs: object,
):
    return BettingRoundReconstructionEngine().complete(
        model,
        hand_id="generic-hand",
        seat_by_actor={name: index for index, name in enumerate(model.players, 1)},
        evidence_by_actor=evidence,
        consequence=consequence,
        source_gap_boundaries={"after": 10, "before": 20},
        previous_canonical_action={"actor": "A", "semantic_action": "RAISE_TO"},
        next_observed_event={"type": consequence.value},
        **kwargs,
    )


def test_h3_class_uncalled_return_materializes_and_resolves_missing_fold() -> None:
    completion = _complete(
        _raised_heads_up(),
        {
            "B": ActionEvidence(
                actor="B",
                seat=2,
                stack_before=900,
                stack_after=900,
                stack_delta=0,
                stack_confirmed=True,
            )
        },
        DownstreamConsequence.UNCONTESTED_HAND_END,
        winner_actor="A",
        must_remain_live=["A"],
        required_uncalled_return_actor="A",
        required_uncalled_return_amount=200,
    )

    assert completion.transition_allowed
    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.FOLD
    ]
    slot = completion.slots[0].public()
    assert slot["slot_type"] == "MANDATORY_MISSING_ACTION"
    assert slot["actor"] == "B"
    assert slot["amount_to_call"] == 200
    assert slot["current_bet"] == 300
    assert slot["actor_contribution"] == 100
    assert slot["last_full_raise"] == 200
    assert slot["pending_responders_before"] == ["B"]
    assert slot["provenance"] == "DERIVED_MISSING_SLOT"
    assert not slot["blocker"]
    assert (
        ActionResolutionReason.
        DERIVED_FOLD_FROM_UNCALLED_RETURN_AND_UNCONTESTED_END.value
        in completion.resolution.reason_codes
    )


def test_missing_call_is_applied_before_next_street_can_be_accepted() -> None:
    completion = _complete(
        _raised_heads_up(),
        {
            "B": ActionEvidence(
                actor="B",
                seat=2,
                stack_before=900,
                stack_after=700,
                stack_delta=-200,
                stack_confirmed=True,
                contribution_after=300,
            )
        },
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=["A", "B"],
    )

    assert completion.round_closed
    assert completion.pending_responders_after == []
    assert completion.resolved_sequence[0].semantic_type is SemanticType.CALL


def test_unique_legal_prefix_advances_to_the_next_unresolved_responder() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 1_000, "B": 1_000, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "C", 100)
    assert not model.apply(SemanticType.RAISE_TO, "A", 300).contradictions

    completion = _complete(
        model,
        {
            "B": ActionEvidence(
                actor="B",
                seat=2,
                stack_before=1_000,
                stack_after=1_000,
                stack_delta=0,
                stack_confirmed=True,
            )
        },
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=["A", "C"],
    )

    assert not completion.transition_allowed
    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.FOLD
    ]
    assert completion.slots[0].actor == "B"
    assert not completion.slots[0].blocker
    assert completion.slots[-1].actor == "C"
    assert completion.slots[-1].blocker
    assert completion.pending_responders_after == ["C"]
    assert (
        ActionResolutionReason.DERIVED_MAXIMAL_COMMON_LEGAL_PREFIX.value
        in completion.resolution.reason_codes
    )
    # Stage 4 commits each SUPPORTED derived action immediately to the same
    # authoritative round before the next slot is materialized.
    assert model.next_actor() == "C"


@pytest.mark.parametrize("street", ["flop", "turn", "river"])
def test_missing_check_around_uses_same_completion_engine_on_every_postflop_street(
    street: str,
) -> None:
    model = BettingRound(
        ["A", "B"],
        street=street,
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    evidence = {
        actor: ActionEvidence(
            actor=actor,
            seat=seat,
            stack_before=1_000,
            stack_after=1_000,
            stack_delta=0,
            stack_confirmed=True,
        )
        for seat, actor in enumerate(("A", "B"), 1)
    }

    completion = _complete(
        model,
        evidence,
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=["A", "B"],
    )

    assert completion.transition_allowed
    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.CHECK,
        SemanticType.CHECK,
    ]
    assert len(completion.slots) == 2


def test_multiway_slots_are_materialized_sequentially_against_updated_state() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 1_000, "B": 1_000, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "C", 100)
    assert not model.apply(SemanticType.RAISE_TO, "A", 300).contradictions

    completion = _complete(
        model,
        {
            "B": ActionEvidence(
                actor="B", stack_before=1_000, stack_after=1_000,
                stack_delta=0, stack_confirmed=True,
            ),
            "C": ActionEvidence(
                actor="C", stack_before=900, stack_after=700,
                stack_delta=-200, stack_confirmed=True,
            ),
        },
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=["A", "C"],
    )

    assert [row.actor for row in completion.resolved_sequence] == ["B", "C"]
    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.FOLD,
        SemanticType.CALL,
    ]
    assert completion.slots[1].pending_responders_before == ["C"]


@pytest.mark.parametrize("street", ["flop", "turn", "river"])
def test_postflop_bet_missing_fold_closes_hand_without_skipping_response(
    street: str,
) -> None:
    model = BettingRound(
        ["A", "B"],
        street=street,
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    assert not model.apply(SemanticType.BET, "A", 100).contradictions

    completion = _complete(
        model,
        {
            "B": ActionEvidence(
                actor="B", stack_before=1_000, stack_after=1_000,
                stack_delta=0, stack_confirmed=True,
            )
        },
        DownstreamConsequence.UNCONTESTED_HAND_END,
        winner_actor="A",
        must_remain_live=["A"],
        required_uncalled_return_actor="A",
        required_uncalled_return_amount=100,
    )

    assert completion.transition_allowed
    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.FOLD
    ]


@pytest.mark.parametrize("street", ["flop", "turn", "river"])
def test_postflop_bet_missing_call_closes_round_before_progression(
    street: str,
) -> None:
    model = BettingRound(
        ["A", "B"],
        street=street,
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    assert not model.apply(SemanticType.BET, "A", 100).contradictions

    completion = _complete(
        model,
        {
            "B": ActionEvidence(
                actor="B", stack_before=1_000, stack_after=900,
                stack_delta=-100, stack_confirmed=True,
                contribution_after=100,
            )
        },
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=["A", "B"],
    )

    assert completion.transition_allowed
    assert completion.resolved_sequence[0].semantic_type is SemanticType.CALL


def test_missing_raise_recursively_creates_new_response_slots() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        street="flop",
        stacks={"A": 1_000, "B": 1_000, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    assert not model.apply(SemanticType.BET, "A", 100).contradictions

    completion = _complete(
        model,
        {
            "B": ActionEvidence(
                actor="B", stack_before=1_000, stack_after=700,
                stack_delta=-300, stack_confirmed=True,
                contribution_after=300,
            ),
            "C": ActionEvidence(
                actor="C", stack_before=1_000, stack_after=1_000,
                stack_delta=0, stack_confirmed=True,
            ),
            "A": ActionEvidence(
                actor="A", stack_before=900, stack_after=700,
                stack_delta=-200, stack_confirmed=True,
                contribution_after=300,
            ),
        },
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=["A", "B"],
    )

    assert completion.transition_allowed
    assert [row.actor for row in completion.resolved_sequence] == ["B", "C", "A"]
    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.RAISE_TO,
        SemanticType.FOLD,
        SemanticType.CALL,
    ]
    assert completion.slots[2].pending_responders_before == ["A"]


def test_sb_complete_then_missing_bb_option_is_derived_as_check() -> None:
    model = BettingRound(
        ["SB", "BB"],
        stacks={"SB": 1_000, "BB": 1_000},
        action_order=["SB", "BB"],
        first_actor="SB",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.SMALL_BLIND, "SB", 50)
    model.observe_forced_bet(SemanticType.BIG_BLIND, "BB", 100)

    completion = _complete(
        model,
        {
            "SB": ActionEvidence(
                actor="SB", stack_before=950, stack_after=900,
                stack_delta=-50, stack_confirmed=True,
                contribution_after=100,
            ),
            "BB": ActionEvidence(
                actor="BB", stack_before=900, stack_after=900,
                stack_delta=0, stack_confirmed=True,
            ),
        },
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=["SB", "BB"],
    )

    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.CALL,
        SemanticType.CHECK,
    ]


def test_bb_raise_requires_and_resolves_missing_sb_fold_before_hand_end() -> None:
    model = BettingRound(
        ["SB", "BB"],
        stacks={"SB": 1_000, "BB": 1_000},
        action_order=["SB", "BB"],
        first_actor="SB",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.SMALL_BLIND, "SB", 50)
    model.observe_forced_bet(SemanticType.BIG_BLIND, "BB", 100)
    assert not model.apply(SemanticType.CALL, "SB", 50).contradictions
    assert not model.apply(SemanticType.RAISE_TO, "BB", 300).contradictions

    completion = _complete(
        model,
        {
            "SB": ActionEvidence(
                actor="SB", stack_before=900, stack_after=900,
                stack_delta=0, stack_confirmed=True,
            )
        },
        DownstreamConsequence.UNCONTESTED_HAND_END,
        winner_actor="BB",
        must_remain_live=["BB"],
        required_uncalled_return_actor="BB",
        required_uncalled_return_amount=200,
    )

    assert completion.transition_allowed
    assert completion.resolved_sequence[0].semantic_type is SemanticType.FOLD


def test_h5_class_short_all_in_showdown_call_then_other_responder_fold() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 11_977, "B": 30_000, "C": 27_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=350,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "C", 350)
    assert not model.apply(SemanticType.RAISE_TO, "A", 700).contradictions
    assert not model.apply(SemanticType.RAISE_TO, "B", 1_175).contradictions
    assert not model.apply(SemanticType.RAISE_TO, "C", 12_655).contradictions

    completion = _complete(
        model,
        {
            "B": ActionEvidence(
                actor="B",
                stack_before=model.players["B"].stack_remaining,
                stack_after=model.players["B"].stack_remaining,
                stack_delta=0,
                stack_confirmed=True,
            )
        },
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=["A", "C"],
    )

    assert completion.transition_allowed
    assert [row.actor for row in completion.resolved_sequence] == ["A", "B"]
    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.CALL_ALL_IN,
        SemanticType.FOLD,
    ]


def test_multiple_legal_hypotheses_create_explicit_blocker_not_a_guess() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        street="flop",
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    completion = _complete(
        model,
        {},
        DownstreamConsequence.NEXT_STREET,
    )

    assert completion.status is ActionResolutionStatus.UNRESOLVED
    assert not completion.transition_allowed
    slot = completion.slots[0]
    assert slot.blocker
    assert slot.actor == "A"
    assert {row["semantic_action"] for row in slot.legal_action_hypotheses} >= {
        "FOLD", "CHECK", "BET"
    }


def test_showdown_participant_fold_is_explicitly_rejected() -> None:
    result = _complete(
        _raised_heads_up(),
        {
            "B": ActionEvidence(
                actor="B", stack_before=900, stack_after=900,
                stack_delta=0, stack_confirmed=True,
            )
        },
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=["A", "B"],
    )

    assert not result.transition_allowed
    assert any(
        row["reason_code"]
        == ActionResolutionReason.REJECTED_FOLD_CONTRADICTS_SHOWDOWN_PARTICIPATION.value
        for row in result.resolution.rejected_candidates
    )


def test_fast_later_actor_inference_cannot_fold_downstream_showdown_player() -> None:
    hand = {
        "hand_id": "showdown-fast-path",
        "seat_map": {1: "A", 2: "B", 3: "C"},
        "active_players_at_hand_start": ["A", "B", "C"],
        "starting_stacks": {"A": 1_000, "B": 1_000, "C": 1_000},
        "blinds": {"small_blind": 50, "big_blind": 100},
        "forced_bets": [
            {"event_type": "posts_small_blind", "actor": "B", "actor_seat": 2, "amount": 50},
            {"event_type": "posts_big_blind", "actor": "C", "actor_seat": 3, "amount": 100},
        ],
        "preflop_events": [],
        "flop_events": [],
        "turn_events": [],
        "river_events": [],
        "showdown_events": [
            {
                "event_type": "shows",
                "actor": "A",
                "source": {"source_frame_index": 20},
            }
        ],
    }
    row = {
        "timestamp_sec": 0.5,
        "source_frame_index": 10,
        "merge_frame_pos": 1,
        "street": "preflop",
        "action_bet_changed_by_seat": {2: True},
        "sizing_candidate_by_seat": {2: 100},
        "sizing_raw_text_by_seat": {2: "100"},
        "sizing_confidence_by_seat": {2: 0.9},
        "sizing_status_by_seat": {2: "READ"},
        "stack_delta_by_seat": {1: 0},
        "stack_chips_by_seat": {},
        "stack_observation_state_by_seat": {},
    }

    report = apply_primary_betting_reconstruction(hand, anchors=[row])

    assert not any(
        event.get("actor") == "A" and event.get("semantic_action") == "FOLD"
        for event in report["events"]
    )
    slot = next(
        row
        for row in report["mandatory_missing_action_slots"]
        if row.get("actor") == "A"
    )
    assert slot["blocker"]
    assert any(
        rejection.get("reason_code")
        == ActionResolutionReason.REJECTED_FOLD_CONTRADICTS_SHOWDOWN_PARTICIPATION.value
        for rejection in slot["rejection_reasons"]
    )


def test_all_in_lock_starts_later_streets_already_closed() -> None:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": 100, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    assert not model.apply(SemanticType.BET_ALL_IN, "A", 100).contradictions
    assert not model.apply(SemanticType.CALL, "B", 100).contradictions
    model.start_new_street("flop", action_order=["A", "B"], first_actor="B")

    assert model.closed
    assert model.all_in_lock
    assert model.next_actor() is None


def test_terminal_board_street_inherits_proven_all_in_lock_without_action() -> None:
    hand = {
        "primary_betting_report": {
            "street_transitions_applied": 2,
            "street_start_states": {
                "flop": {"street": "flop", "all_in_lock": True},
                "turn": {"street": "turn", "all_in_lock": True},
            },
            "betting_round_completion_audit": {},
            "final_state": {
                "street": "turn",
                "closed": True,
                "all_in_lock": True,
            },
        },
        "board": {
            "slots": [
                {"slot": "FLOP_1", "presence_state": "PRESENT"},
                {"slot": "FLOP_2", "presence_state": "PRESENT"},
                {"slot": "FLOP_3", "presence_state": "PRESENT"},
                {"slot": "TURN", "presence_state": "PRESENT"},
                {"slot": "RIVER", "presence_state": "PRESENT"},
            ]
        },
    }

    _carry_forward_all_in_lock_streets(hand)

    report = hand["primary_betting_report"]
    assert report["street_start_states"]["river"]["all_in_lock"]
    river = report["betting_round_completion_audit"]["river"]
    assert river["validation_status"] == "VALIDATED_ALL_IN_LOCK"
    assert river["pending_responders_final"] == []
    assert river["observed_actions"] == []
    assert report["final_state"]["street"] == "river"


def test_h6_class_oversized_aggression_is_not_silently_canonical() -> None:
    result = _aggressive_settlement_conflicts(
        [
            {
                "street": "preflop",
                "actor": "A",
                "semantic_action": "RAISE_TO",
                "incremental_amount": 14_228,
            }
        ],
        [
            {
                "event_type": "collected_main_pot",
                "resolved_amount": 980,
                "settlement_status": "APPLIED",
            },
            {
                "event_type": "uncalled_bet_returned",
                "resolved_amount": 350,
                "settlement_status": "REJECTED_NO_SOURCE_CONTRIBUTION",
            },
        ],
    )

    assert result["status"] == "CONTRADICTED"
    assert result["conflicts"][0]["code"] == (
        "AGGRESSIVE_CONTRIBUTION_EXCEEDS_EXPLAINABLE_FINAL_POT"
    )


def test_supported_return_explains_large_aggression() -> None:
    result = _aggressive_settlement_conflicts(
        [
            {
                "street": "river",
                "actor": "A",
                "semantic_action": "BET",
                "incremental_amount": 1_596,
            }
        ],
        [
            {
                "event_type": "collected_main_pot",
                "resolved_amount": 3_191,
                "settlement_status": "APPLIED",
            },
            {
                "event_type": "uncalled_bet_returned",
                "resolved_amount": 1_596,
                "settlement_status": "APPLIED",
            },
        ],
    )

    assert result["status"] == "SUPPORTED"
    assert result["conflicts"] == []


def test_sizing_action_is_not_rejected_by_lagging_pre_action_top_snapshot() -> None:
    event = {
        "street": "preflop",
        "actor": "A",
        "actor_seat": 1,
        "expected_actor": "A",
        "expected_actor_seat": 1,
        "semantic_action": "RAISE_TO",
        "event_type": "raises_to",
        "incremental_amount": 1_000,
        "total_street_contribution": 1_175,
        "raise_to": 1_175,
        "status": "SUPPORTED",
        "evidence_source": "sizing",
        "top_live_pot_chips": 1_505,
        "center_collected_pot_chips": 280,
        "other_outstanding_bets_chips": 1_050,
        "poker_math": {"status": "SUPPORTED"},
        "source_frame_index": 100,
    }

    projection = project_primary_ledger_events(
        {
            "hand_id": "lagging-top",
            "seat_map": {1: "A"},
            "primary_betting_events": [event],
        }
    )

    assert projection["projection_table"][0]["projection_status"] == "APPLIED"


@pytest.mark.parametrize("players", [3, 4])
def test_n_way_passive_round_is_recursively_completed_before_next_street(
    players: int,
) -> None:
    names = tuple(chr(ord("A") + index) for index in range(players))
    model = BettingRound(
        names,
        street="flop",
        stacks={name: 1_000 for name in names},
        action_order=names,
        first_actor=names[0],
        minimum_open_size=100,
    )
    completion = _complete(
        model,
        {
            actor: ActionEvidence(
                actor=actor,
                seat=index,
                stack_before=1_000,
                stack_after=1_000,
                stack_delta=0,
                stack_confirmed=True,
                action_roi_changed=False,
            )
            for index, actor in enumerate(names, 1)
        },
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=names,
    )

    assert completion.transition_allowed
    assert [row.actor for row in completion.resolved_sequence] == list(names)
    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.CHECK
    ] * players
    assert completion.pending_responders_after == []


def test_aggressive_roi_or_stack_delta_prevents_false_check_around() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        street="flop",
        stacks={"A": 1_000, "B": 1_000, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    completion = _complete(
        model,
        {
            "A": ActionEvidence(
                actor="A",
                stack_before=1_000,
                stack_after=800,
                stack_delta=-200,
                stack_confirmed=True,
                sizing_total=200,
                sizing_confidence=0.9,
                action_roi_changed=True,
            ),
            "B": ActionEvidence(
                actor="B", stack_before=1_000, stack_after=1_000,
                stack_delta=0, stack_confirmed=True,
            ),
            "C": ActionEvidence(
                actor="C", stack_before=1_000, stack_after=1_000,
                stack_delta=0, stack_confirmed=True,
            ),
        },
        DownstreamConsequence.NEXT_STREET,
        must_remain_live=["A", "B", "C"],
    )

    assert not completion.transition_allowed
    assert not any(
        row.semantic_type is SemanticType.CHECK
        for row in completion.resolved_sequence
    )


@pytest.mark.parametrize(
    ("forced", "owed", "expected", "reason"),
    [
        (None, 0, SemanticType.CHECK, "DERIVED_AUTO_CHECK_SITOUT_NO_AMOUNT_OWED"),
        ("raise", 200, SemanticType.FOLD, "DERIVED_AUTO_FOLD_SITOUT_FACING_BET"),
    ],
)
def test_confirmed_sitout_action_does_not_require_numeric_stack(
    forced: str | None,
    owed: int,
    expected: SemanticType,
    reason: str,
) -> None:
    model = BettingRound(
        ["S", "A"],
        stacks={"S": None, "A": 1_000},
        action_order=["S", "A"],
        first_actor="S",
        minimum_open_size=100,
    )
    if forced == "raise":
        model.observe_forced_bet(SemanticType.BIG_BLIND, "S", 100)
        model.action_order = ("A", "S")
        model.first_actor = "A"
        assert not model.apply(SemanticType.RAISE_TO, "A", 300).contradictions
    completion = _complete(
        model,
        {
            "S": ActionEvidence(
                actor="S",
                seat=1,
                stack_before=None,
                stack_after=None,
                stack_delta=None,
                stack_confirmed=False,
                seat_state="SITOUT",
                seat_status_confirmed=True,
                seat_status_confidence=0.96,
                seat_status_source_frames=(10, 20, 30),
            ),
            "A": ActionEvidence(
                actor="A",
                stack_before=700,
                stack_after=700,
                stack_delta=0,
                stack_confirmed=True,
            ),
        },
        (
            DownstreamConsequence.UNCONTESTED_HAND_END
            if expected is SemanticType.FOLD
            else DownstreamConsequence.NEXT_STREET
        ),
        winner_actor="A" if expected is SemanticType.FOLD else None,
        required_uncalled_return_actor="A" if expected is SemanticType.FOLD else None,
        required_uncalled_return_amount=200 if expected is SemanticType.FOLD else None,
    )

    assert completion.transition_allowed
    row = completion.resolved_sequence[0]
    assert row.semantic_type is expected
    assert row.automatic is True
    assert row.reason_code == reason
    assert completion.slots[0].automatic is True
    assert completion.slots[0].amount_to_call == owed


def test_contradicted_sizing_recovery_reconsiders_supported_same_seat_value() -> None:
    model = BettingRound(
        ["A", "S"],
        stacks={"A": 10_000, "S": None},
        action_order=["A", "S"],
        first_actor="A",
        minimum_open_size=300,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "S", 300)
    rejected = {
        "actor": "A",
        "actor_seat": 1,
        "street": "preflop",
        "semantic_action": "RAISE_TO",
        "incremental_amount": 14_228,
        "total_street_contribution": 14_228,
        "raise_to": 14_228,
        "source_frame_index": 20,
    }
    rows = [
        {
            "street": "preflop",
            "source_frame_index": 20,
            "action_bet_changed_by_seat": {1: True, 2: True},
            "sizing_candidate_by_seat": {1: 14_228, 2: 700},
            "sizing_raw_text_by_seat": {1: "14228", 2: "700"},
            "sizing_confidence_by_seat": {1: 0.9, 2: 0.9},
        },
        {
            "street": "preflop",
            "source_frame_index": 21,
            "action_bet_changed_by_seat": {1: True},
            "sizing_candidate_by_seat": {1: 700},
            "sizing_raw_text_by_seat": {1: "700"},
            "sizing_confidence_by_seat": {1: 0.94},
            "stack_delta_by_seat": {1: -700},
        },
    ]
    source = [
        {
            "candidate_id": "source:A:21",
            "actor": "A",
            "actor_seat": 1,
            "source_street": "preflop",
            "event_type": "raises_to",
            "amount": 700,
            "event_source_frame": 21,
        }
    ]

    recovery = _recover_seat_bound_action(
        model,
        expected_actor="A",
        expected_seat=1,
        rejected_event=rejected,
        rows=rows,
        source_actions=source,
        window_after_frame=10,
        window_before_frame=30,
        explainable_terminal_chips=1_500,
    )

    assert recovery["status"] == "RECOVERED"
    assert recovery["replacement_sizing"] == 700
    assert recovery["hypothesis"].semantic_type is SemanticType.RAISE_TO
    assert recovery["hypothesis"].amount_for_model == 700
    assert any(
        row["seat"] == 2 and row["disposition"] == "NOT_REBOUND_TO_EXPECTED_ACTOR"
        for row in recovery["cross_seat_observations"]
    )
    assert model.current_target == 300
    assert model.next_actor() == "A"


def test_stale_sizing_from_other_seat_cannot_be_rebound_during_recovery() -> None:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "B", 100)
    recovery = _recover_seat_bound_action(
        model,
        expected_actor="A",
        expected_seat=1,
        rejected_event={
            "actor": "A",
            "actor_seat": 1,
            "street": "preflop",
            "raise_to": 14_228,
        },
        rows=[
            {
                "street": "preflop",
                "source_frame_index": 20,
                "action_bet_changed_by_seat": {2: True},
                "sizing_candidate_by_seat": {2: 700},
                "sizing_raw_text_by_seat": {2: "700"},
                "sizing_confidence_by_seat": {2: 0.99},
            }
        ],
        source_actions=[],
        window_after_frame=10,
        window_before_frame=30,
        explainable_terminal_chips=1_000,
    )

    assert recovery["status"] == "SIZING_UNRESOLVED"
    assert recovery["replacement_sizing"] is None
    assert recovery["cross_seat_observations"][0]["seat"] == 2


def test_ordered_recovery_reaches_later_return_aggressor_without_cross_seat_rebind() -> None:
    model = BettingRound(
        ["A", "B", "C", "D", "E"],
        stacks={name: 10_000 for name in "ABCDE"},
        action_order=["A", "B", "C", "D", "E"],
        first_actor="A",
        minimum_open_size=350,
    )
    model.observe_forced_bet(SemanticType.SMALL_BLIND, "D", 175)
    model.observe_forced_bet(SemanticType.BIG_BLIND, "E", 350)
    street_events = [
        {
            "event_type": "folds",
            "actor": actor,
            "source": {"source_frame_index": frame},
        }
        for actor, frame in (("A", 10), ("B", 20), ("C", 30))
    ]

    recovery = _recover_ordered_suffix_to_return_aggressor(
        model,
        street_events=street_events,
        seat_by_actor={name: index for index, name in enumerate("ABCDE", 1)},
        return_actor="D",
        return_amount=350,
        winner_actor="D",
        window_after_frame=0,
        window_before_frame=40,
        explainable_terminal_chips=980,
    )

    assert recovery["status"] == "RECOVERED"
    assert recovery["replacement_sizing"] == 700
    assert [row.actor for row in recovery["sequence"]] == ["A", "B", "C", "D"]
    assert [row.semantic_type for row in recovery["sequence"]] == [
        SemanticType.FOLD,
        SemanticType.FOLD,
        SemanticType.FOLD,
        SemanticType.RAISE_TO,
    ]
    assert recovery["hypothesis"].amount_for_model == 700
    assert model.next_actor() == "A"
    assert model.current_target == 350

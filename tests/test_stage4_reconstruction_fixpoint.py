from __future__ import annotations

from copy import deepcopy

import pytest

from app.poker.primary_betting import (
    _reconcile_primary_slots_with_accepted_events,
    _replay_primary_tail_from_checkpoint,
    reconcile_primary_betting_after_canonical_inference,
)
from app.poker.shadow_validation.betting import BettingRound
from app.poker.shadow_validation.models import SemanticType, ValidationStatus
from app.poker.shadow_validation.reconstruction import (
    ActionEvidence,
    ActionHypothesis,
    ActionResolution,
    ActionResolutionStatus,
    BettingRoundReconstructionEngine,
    DownstreamConsequence,
    ReconstructionStopReason,
)


def _complete(
    model: BettingRound,
    evidence: dict[str, ActionEvidence],
    *,
    consequence: DownstreamConsequence = DownstreamConsequence.NEXT_STREET,
    must_remain_live: tuple[str, ...] = (),
    winner_actor: str | None = None,
    required_uncalled_return_actor: str | None = None,
    required_uncalled_return_amount: int | None = None,
    max_iterations: int = 64,
    resolver=None,
):
    return BettingRoundReconstructionEngine(
        resolver=resolver,
        max_iterations=max_iterations,
    ).complete(
        model,
        hand_id="stage4-generic",
        seat_by_actor={name: index for index, name in enumerate(model.players, 1)},
        evidence_by_actor=evidence,
        consequence=consequence,
        must_remain_live=must_remain_live,
        winner_actor=winner_actor,
        required_uncalled_return_actor=required_uncalled_return_actor,
        required_uncalled_return_amount=required_uncalled_return_amount,
        source_gap_boundaries={"after": 10, "before": 20},
        next_observed_event={"type": consequence.value},
    )


def _raised_three_way() -> BettingRound:
    model = BettingRound(
        ["A", "B", "C"],
        stacks={"A": 1_000, "B": 1_000, "C": 1_000},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    model.observe_forced_bet(SemanticType.BIG_BLIND, "C", 100)
    assert model.apply(SemanticType.RAISE_TO, "A", 300).status is ValidationStatus.SUPPORTED
    return model


def test_call_then_fold_recomputes_expected_actor_from_new_state() -> None:
    model = _raised_three_way()
    completion = _complete(
        model,
        {
            "B": ActionEvidence(
                actor="B", stack_before=1_000, stack_after=700,
                stack_delta=-300, stack_confirmed=True,
                contribution_after=300,
            ),
            "C": ActionEvidence(
                actor="C", stack_before=900, stack_after=900,
                stack_delta=0, stack_confirmed=True,
            ),
        },
        must_remain_live=("A", "B"),
    )

    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.CALL,
        SemanticType.FOLD,
    ]
    assert [row["mandatory_slot_before"]["actor"] for row in completion.iteration_trace] == [
        "B", "C"
    ]
    assert completion.iteration_trace[0]["expected_actor_after"] == "C"
    assert completion.stop_reason == ReconstructionStopReason.ROUND_CLOSED.value
    assert model.closed


def test_fold_then_call_recomputes_pending_responder() -> None:
    model = _raised_three_way()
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
                contribution_after=300,
            ),
        },
        must_remain_live=("A", "C"),
    )

    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.FOLD,
        SemanticType.CALL,
    ]
    assert completion.iteration_trace[0]["pending_responders_after"] == ["C"]
    assert completion.iteration_trace[0]["new_slot_after"]["actor"] == "C"


@pytest.mark.parametrize("players", [2, 3])
def test_two_and_three_consecutive_missing_actions_use_fresh_slots(players: int) -> None:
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
            name: ActionEvidence(
                actor=name, stack_before=1_000, stack_after=1_000,
                stack_delta=0, stack_confirmed=True,
            )
            for name in names
        },
        must_remain_live=names,
    )

    assert [row.actor for row in completion.resolved_sequence] == list(names)
    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.CHECK
    ] * players
    assert [row["iteration_index"] for row in completion.iteration_trace] == list(
        range(1, players + 1)
    )
    assert all(
        row["fingerprint_before"] != row["fingerprint_after"]
        for row in completion.iteration_trace
    )


def test_derived_call_closes_street_and_destroys_old_slot() -> None:
    model = BettingRound(
        ["A", "B"],
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    assert model.apply(SemanticType.BET, "A", 100).status is ValidationStatus.SUPPORTED
    completion = _complete(
        model,
        {
            "B": ActionEvidence(
                actor="B", stack_before=1_000, stack_after=900,
                stack_delta=-100, stack_confirmed=True,
                contribution_after=100,
            )
        },
        must_remain_live=("A", "B"),
    )

    assert completion.transition_allowed
    assert completion.iteration_trace[-1]["new_slot_after"] is None
    assert completion.iteration_trace[-1]["expected_actor_after"] is None


def test_short_all_in_updates_order_without_reopening_raise_rights() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        street="flop",
        stacks={"A": 1_000, "B": 1_000, "C": 150},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    assert model.apply(SemanticType.BET, "A", 100).status is ValidationStatus.SUPPORTED
    assert model.apply(SemanticType.CALL, "B", 100).status is ValidationStatus.SUPPORTED
    completion = _complete(
        model,
        {
            "C": ActionEvidence(
                actor="C", stack_before=150, stack_after=0,
                stack_delta=-150, stack_confirmed=True,
                contribution_after=150, visual_all_in=True,
            ),
            "A": ActionEvidence(
                actor="A", stack_before=900, stack_after=850,
                stack_delta=-50, stack_confirmed=True,
                contribution_after=150,
            ),
            "B": ActionEvidence(
                actor="B", stack_before=900, stack_after=850,
                stack_delta=-50, stack_confirmed=True,
                contribution_after=150,
            ),
        },
        must_remain_live=("A", "B", "C"),
    )

    assert completion.resolved_sequence[0].semantic_type is SemanticType.RAISE_TO_ALL_IN
    after_short = completion.iteration_trace[0]["state_after"]
    assert after_short["expected_actor"] == "A"
    assert after_short["reopen_blocked"] == ["A", "B"]
    next_legal = {
        row["semantic_action"]
        for row in completion.iteration_trace[1]["legal_hypotheses_before"]
    }
    assert "RAISE_TO" not in next_legal
    assert "RAISE_TO_ALL_IN" not in next_legal


def test_full_raise_reopens_answers_and_raise_rights() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        street="flop",
        stacks={name: 1_000 for name in "ABC"},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    assert model.apply(SemanticType.BET, "A", 100).status is ValidationStatus.SUPPORTED
    assert model.apply(SemanticType.CALL, "B", 100).status is ValidationStatus.SUPPORTED
    completion = _complete(
        model,
        {
            "C": ActionEvidence(
                actor="C", stack_before=1_000, stack_after=700,
                stack_delta=-300, stack_confirmed=True,
                contribution_after=300,
            ),
            "A": ActionEvidence(
                actor="A", stack_before=900, stack_after=700,
                stack_delta=-200, stack_confirmed=True,
                contribution_after=300,
            ),
            "B": ActionEvidence(
                actor="B", stack_before=900, stack_after=700,
                stack_delta=-200, stack_confirmed=True,
                contribution_after=300,
            ),
        },
        must_remain_live=("A", "B", "C"),
    )

    assert completion.resolved_sequence[0].semantic_type is SemanticType.RAISE_TO
    after_raise = completion.iteration_trace[0]["state_after"]
    assert after_raise["pending_responders"] == ["A", "B"]
    assert after_raise["reopen_blocked"] == []
    next_legal = {
        row["semantic_action"]
        for row in completion.iteration_trace[1]["legal_hypotheses_before"]
    }
    assert "RAISE_TO" in next_legal


def test_first_proof_can_leave_second_slot_honestly_ambiguous() -> None:
    model = _raised_three_way()
    completion = _complete(
        model,
        {
            "B": ActionEvidence(
                actor="B", stack_before=1_000, stack_after=1_000,
                stack_delta=0, stack_confirmed=True,
            )
        },
        must_remain_live=("A", "C"),
    )

    assert [row.semantic_type for row in completion.resolved_sequence] == [
        SemanticType.FOLD
    ]
    assert completion.iteration_trace[0]["progress_made"] is True
    assert completion.iteration_trace[1]["progress_made"] is False
    assert completion.iteration_trace[1]["stop_reason"] == "NO_PROGRESS"
    assert completion.slots[-1].actor == "C"
    assert completion.slots[-1].blocker


class _UnsupportedAllInResolver:
    def resolve(self, model, **kwargs):
        actor = str(model.next_actor())
        hypothesis = ActionHypothesis(
            actor=actor,
            seat=1,
            semantic_type=SemanticType.BET_ALL_IN,
            amount_for_model=50,
            incremental_amount=50,
            contribution_before=0,
            contribution_after=50,
            current_bet_before=0,
            owed_before=0,
            stack_before=None,
            stack_after=None,
        )
        return ActionResolution(
            status=ActionResolutionStatus.DERIVED_MULTI_EVIDENCE,
            consequence=kwargs["consequence"],
            expected_actor=actor,
            resolved_sequence=[hypothesis],
        )


class _ContradictedBetResolver:
    def resolve(self, model, **kwargs):
        actor = str(model.next_actor())
        hypothesis = ActionHypothesis(
            actor=actor,
            seat=1,
            semantic_type=SemanticType.BET,
            amount_for_model=50,
            incremental_amount=50,
            contribution_before=0,
            contribution_after=50,
            current_bet_before=0,
            owed_before=0,
            stack_before=1_000,
            stack_after=950,
        )
        return ActionResolution(
            status=ActionResolutionStatus.DERIVED_MULTI_EVIDENCE,
            consequence=kwargs["consequence"],
            expected_actor=actor,
            resolved_sequence=[hypothesis],
        )


def test_unresolved_apply_does_not_mutate_authoritative_state() -> None:
    model = BettingRound(
        ["A", "B"],
        street="flop",
        stacks={"A": None, "B": None},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    before = model.public()
    completion = _complete(model, {}, resolver=_UnsupportedAllInResolver())

    assert completion.resolved_sequence == []
    assert completion.iteration_trace[0]["apply_status"] == "UNRESOLVED"
    assert completion.iteration_trace[0]["fingerprint_before"] == completion.iteration_trace[0]["fingerprint_after"]
    assert model.public() == before


def test_contradicted_apply_does_not_mutate_authoritative_state() -> None:
    model = BettingRound(
        ["A", "B"],
        street="flop",
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    before = model.public()
    completion = _complete(model, {}, resolver=_ContradictedBetResolver())

    assert completion.resolved_sequence == []
    assert completion.status is ActionResolutionStatus.CONTRADICTED
    assert completion.iteration_trace[0]["apply_status"] == "CONTRADICTED"
    assert completion.iteration_trace[0]["fingerprint_before"] == completion.iteration_trace[0]["fingerprint_after"]
    assert model.public() == before


def test_unchanged_fingerprint_stops_no_progress_and_reports_missing_evidence() -> None:
    model = BettingRound(
        ["A", "B"],
        street="flop",
        stacks={"A": None, "B": None},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    completion = _complete(model, {})

    trace = completion.iteration_trace[0]
    assert trace["stop_reason"] == "NO_PROGRESS"
    assert trace["fingerprint_before"] == trace["fingerprint_after"]
    requirements = {
        row["fact"] for row in completion.slots[0].missing_evidence_requirements
    }
    assert {"stack", "sizing", "numeric_or_text_evidence"} <= requirements
    assert all(
        row["recovery_chain"][-1] == "UNKNOWN_OR_UNRESOLVED"
        for row in completion.slots[0].missing_evidence_requirements
    )


def test_iteration_cap_is_diagnostic_blocker() -> None:
    model = BettingRound(
        ["A", "B", "C"],
        street="flop",
        stacks={name: 1_000 for name in "ABC"},
        action_order=["A", "B", "C"],
        first_actor="A",
        minimum_open_size=100,
    )
    completion = _complete(
        model,
        {
            name: ActionEvidence(
                actor=name, stack_before=1_000, stack_after=1_000,
                stack_delta=0, stack_confirmed=True,
            )
            for name in "ABC"
        },
        must_remain_live=("A", "B", "C"),
        max_iterations=1,
    )

    assert completion.stop_reason == "ITERATION_LIMIT"
    assert not completion.transition_allowed
    assert completion.slots[-1].blocker
    assert completion.slots[-1].rejection_reasons[0]["reason_code"] == "FIXPOINT_ITERATION_LIMIT_REACHED"


def test_identical_input_has_identical_trace_and_fingerprints() -> None:
    def run():
        model = _raised_three_way()
        return _complete(
            model,
            {
                "B": ActionEvidence(
                    actor="B", stack_before=1_000, stack_after=1_000,
                    stack_delta=0, stack_confirmed=True,
                ),
                "C": ActionEvidence(
                    actor="C", stack_before=900, stack_after=700,
                    stack_delta=-200, stack_confirmed=True,
                    contribution_after=300,
                ),
            },
            must_remain_live=("A", "C"),
        )

    first = run()
    second = run()
    assert first.iteration_trace == second.iteration_trace
    assert [row.state_checkpoint_fingerprint for row in first.slots] == [
        row.state_checkpoint_fingerprint for row in second.slots
    ]


def test_backward_tail_replay_removes_stale_slots_instead_of_patching_them() -> None:
    model = BettingRound(
        ["A", "B"],
        street="flop",
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    prior_slots = [
        {
            "street": "flop", "actor": actor, "action_order_index": index,
            "current_bet": 0, "actor_contribution": 0, "blocker": True,
        }
        for index, actor in enumerate(("A", "B"))
    ]
    events = [
        {
            "street": "flop", "actor": actor, "actor_seat": index,
            "semantic_action": "CHECK", "incremental_amount": 0,
            "derivation_category": "DERIVED_EXISTING_SLOT",
            "provenance_status": "DERIVED_MULTI_EVIDENCE",
        }
        for index, actor in enumerate(("A", "B"), 1)
    ]

    rebuilt = _replay_primary_tail_from_checkpoint(
        initial_model=model,
        events=events,
        target_street="flop",
        postflop_order=("A", "B"),
        seat_by_actor={"A": 1, "B": 2},
        hand_id="backward-tail",
        completion_engine=BettingRoundReconstructionEngine(),
        prior_slots=prior_slots,
    )

    assert rebuilt["status"] == "SUPPORTED"
    assert rebuilt["model"].closed
    assert rebuilt["slots"] == []
    assert all(row["apply_status"] == "SUPPORTED" for row in rebuilt["trace"])
    assert all(slot["blocker"] is True for slot in prior_slots)


def test_backward_tail_replay_materializes_real_missing_derived_action() -> None:
    model = BettingRound(
        ["A", "B"],
        street="flop",
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    rebuilt = _replay_primary_tail_from_checkpoint(
        initial_model=model,
        events=[
            {
                "street": "flop", "actor": "A", "actor_seat": 1,
                "semantic_action": "CHECK", "incremental_amount": 0,
                "total_street_contribution": 0,
                "derivation_category": "DERIVED_MISSING_SLOT",
                "provenance_status": "DERIVED_MULTI_EVIDENCE",
                "evidence": ["later_direct_fact"],
                "fixpoint_iteration": 2,
            }
        ],
        target_street="flop",
        postflop_order=("A", "B"),
        seat_by_actor={"A": 1, "B": 2},
        hand_id="backward-tail-derived",
        completion_engine=BettingRoundReconstructionEngine(),
        prior_slots=[],
    )

    assert rebuilt["status"] == "SUPPORTED"
    assert len(rebuilt["slots"]) == 2
    assert rebuilt["slots"][0].blocker is False
    assert rebuilt["slots"][0].fixpoint_iteration == 2
    assert rebuilt["slots"][1].actor == "B"
    assert rebuilt["slots"][1].blocker is True


def test_backward_tail_replay_rejects_future_direct_actor_conflict() -> None:
    model = BettingRound(
        ["A", "B"],
        street="flop",
        stacks={"A": 1_000, "B": 1_000},
        action_order=["A", "B"],
        first_actor="A",
        minimum_open_size=100,
    )
    rebuilt = _replay_primary_tail_from_checkpoint(
        initial_model=model,
        events=[
            {
                "street": "flop", "actor": "B", "actor_seat": 2,
                "semantic_action": "CHECK", "incremental_amount": 0,
                "provenance_status": "DIRECT_PRIMARY",
            }
        ],
        target_street="flop",
        postflop_order=("A", "B"),
        seat_by_actor={"A": 1, "B": 2},
        hand_id="backward-tail-direct-conflict",
        completion_engine=BettingRoundReconstructionEngine(),
        prior_slots=[],
    )

    assert rebuilt["status"] == "REJECTED"
    assert rebuilt["reason"]["reason_code"] == "REPLAY_DIRECT_OR_DERIVED_ACTOR_CONFLICT"
    assert model.next_actor() == "A"


def _direct_event(actor: str = "A") -> dict[str, object]:
    return {
        "street": "preflop",
        "actor": actor,
        "actor_seat": 1,
        "semantic_action": "FOLD",
        "incremental_amount": 0,
        "total_street_contribution": 0,
        "provenance_status": "DIRECT_PRIMARY",
    }


def _derived_event(actor: str, seat: int) -> dict[str, object]:
    return {
        "street": "preflop",
        "actor": actor,
        "actor_seat": seat,
        "semantic_action": "CALL",
        "incremental_amount": 100,
        "total_street_contribution": 100,
        "provenance_status": "DERIVED_MULTI_EVIDENCE",
    }


def _publish_rebuild(
    target,
    *,
    events,
    blockers,
):
    target["betting_action_source"] = "visual_math_primary"
    target["primary_betting_events"] = deepcopy(events)
    target["primary_betting_by_street"] = {"preflop": deepcopy(events)}
    target["primary_betting_report"] = {
        "events": deepcopy(events),
        "mandatory_missing_action_slots": deepcopy(blockers),
        "state_invariants": {"legal": True},
        "final_state": {"street": "preflop", "events": len(events)},
        "lifecycle_gate": {"expected_actor": None if not blockers else "B"},
    }
    return target["primary_betting_report"]


def test_backward_revisit_rebuilds_tail_until_iteration_two_resolution(monkeypatch) -> None:
    direct = _direct_event()
    fact = _derived_event("C", 3)
    resolved = _derived_event("B", 2)
    blocker = {
        "street": "preflop", "actor": "B", "action_order_index": 1,
        "current_bet": 100, "actor_contribution": 0, "blocker": True,
    }
    hand = {}
    _publish_rebuild(hand, events=[direct], blockers=[blocker])
    calls = {"count": 0}

    def rebuild(target, **_kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            shifted_blocker = {**blocker, "action_order_index": 2}
            return _publish_rebuild(
                target, events=[direct, fact], blockers=[shifted_blocker]
            )
        return _publish_rebuild(
            target, events=[direct, fact, resolved], blockers=[]
        )

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        rebuild,
    )
    audit = reconcile_primary_betting_after_canonical_inference(
        hand,
        anchors=[],
        max_iterations=5,
    )

    assert audit["status"] == "ACCEPTED"
    assert audit["stop_reason"] == "NO_PROGRESS"
    assert len(audit["iterations"]) == 3
    assert audit["iterations"][1]["slots_disappeared_or_resolved"]
    assert audit["iterations"][1]["checkpoint"] == "HAND_START_AUTHORITATIVE_BETTING_STATE"
    assert hand["primary_betting_events"][0] == direct
    assert hand["primary_betting_report"]["backward_revisit_trace"] == audit["iterations"]


def test_backward_revisit_rejects_hypothesis_that_rewrites_future_direct(monkeypatch) -> None:
    direct = _direct_event("A")
    blocker = {
        "street": "preflop", "actor": "B", "action_order_index": 1,
        "current_bet": 100, "actor_contribution": 0, "blocker": True,
    }
    hand = {}
    _publish_rebuild(hand, events=[direct], blockers=[blocker])

    def conflicting_rebuild(target, **_kwargs):
        return _publish_rebuild(
            target,
            events=[_direct_event("X"), _derived_event("B", 2)],
            blockers=[],
        )

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        conflicting_rebuild,
    )
    audit = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[]
    )

    assert audit["status"] == "REJECTED_NON_MONOTONIC"
    assert audit["stop_reason"] == "DIRECT_CONFLICT"
    assert audit["lost_event_signatures"]
    assert hand["primary_betting_events"] == [direct]


def test_backward_revisit_iteration_cap_is_error_not_silent_stop(monkeypatch) -> None:
    direct = _direct_event()
    blocker = {
        "street": "preflop", "actor": "B", "action_order_index": 1,
        "current_bet": 100, "actor_contribution": 0, "blocker": True,
    }
    hand = {}
    _publish_rebuild(hand, events=[direct], blockers=[blocker])
    calls = {"count": 0}

    def always_changes(target, **_kwargs):
        calls["count"] += 1
        events = [direct] + [
            _derived_event(f"D{index}", index + 2)
            for index in range(calls["count"])
        ]
        tail_blocker = {**blocker, "action_order_index": len(events)}
        return _publish_rebuild(
            target, events=events, blockers=[tail_blocker]
        )

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        always_changes,
    )
    audit = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[], max_iterations=2
    )

    assert audit["status"] == "ITERATION_LIMIT"
    assert audit["iteration_limit_reached"] is True
    assert audit["stop_reason"] == "ITERATION_LIMIT"


def test_blocker_growth_with_independent_legal_progress_is_accepted(monkeypatch) -> None:
    direct = _direct_event("A")
    accepted = _derived_event("B", 2)
    recovered = [
        _derived_event("C", 3),
        _derived_event("D", 4),
        _derived_event("E", 5),
    ]
    original_blocker = {
        "street": "preflop",
        "actor": "C",
        "action_order_index": 2,
        "current_bet": 100,
        "actor_contribution": 0,
        "blocker": True,
    }
    candidate_blockers = [
        {
            "street": "flop",
            "actor": "F",
            "action_order_index": 5,
            "current_bet": 0,
            "actor_contribution": 0,
            "blocker": True,
        },
        {
            "street": "turn",
            "actor": "G",
            "action_order_index": 6,
            "current_bet": 0,
            "actor_contribution": 0,
            "blocker": True,
        },
    ]
    hand = {}
    _publish_rebuild(
        hand,
        events=[direct, accepted],
        blockers=[original_blocker],
    )

    def rebuild(target, **_kwargs):
        return _publish_rebuild(
            target,
            events=[direct, accepted, *recovered],
            blockers=candidate_blockers,
        )

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        rebuild,
    )
    audit = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[]
    )

    assert audit["status"] == "ACCEPTED"
    assert audit["original_blocker_count"] == 1
    assert audit["candidate_blocker_count"] == 2
    assert hand["primary_betting_events"] == [direct, accepted, *recovered]
    assert audit["iterations"][0]["accepted_event_order_preserved"] is True
    assert (
        "primary_blocker_count_increased_with_independent_progress"
        in audit["iterations"][0]["decision_reasons"]
    )


def test_previously_resolved_slot_becoming_blocker_is_rejected(monkeypatch) -> None:
    direct = _direct_event("A")
    accepted = _derived_event("B", 2)
    original_slots = [
        {
            "street": "preflop",
            "actor": "B",
            "action_order_index": 1,
            "current_bet": 100,
            "actor_contribution": 0,
            "blocker": False,
        },
        {
            "street": "preflop",
            "actor": "C",
            "action_order_index": 2,
            "current_bet": 100,
            "actor_contribution": 0,
            "blocker": True,
        },
    ]
    hand = {}
    _publish_rebuild(hand, events=[direct, accepted], blockers=original_slots)

    def regressed_rebuild(target, **_kwargs):
        return _publish_rebuild(
            target,
            events=[direct, accepted, _derived_event("C", 3)],
            blockers=[
                {**original_slots[0], "blocker": True},
                {
                    "street": "flop",
                    "actor": "D",
                    "action_order_index": 3,
                    "current_bet": 0,
                    "actor_contribution": 0,
                    "blocker": True,
                },
            ],
        )

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        regressed_rebuild,
    )
    audit = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[]
    )

    assert audit["status"] == "REJECTED_NON_MONOTONIC"
    assert audit["stop_reason"] == "BLOCKER_REGRESSION"
    assert "previously_resolved_slots_became_blockers" in audit["decision_reasons"]
    assert hand["primary_betting_events"] == [direct, accepted]
    assert hand["primary_betting_report"]["mandatory_missing_action_slots"] == original_slots


def test_direct_event_is_protected_even_when_candidate_clears_blockers(monkeypatch) -> None:
    direct = _direct_event("A")
    blocker = {
        "street": "preflop",
        "actor": "B",
        "action_order_index": 1,
        "current_bet": 100,
        "actor_contribution": 0,
        "blocker": True,
    }
    hand = {}
    _publish_rebuild(hand, events=[direct], blockers=[blocker])

    def loses_direct(target, **_kwargs):
        return _publish_rebuild(
            target,
            events=[_derived_event("B", 2)],
            blockers=[],
        )

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        loses_direct,
    )
    audit = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[]
    )

    assert audit["status"] == "REJECTED_NON_MONOTONIC"
    assert audit["stop_reason"] == "DIRECT_CONFLICT"
    assert hand["primary_betting_events"] == [direct]


def test_accepted_event_is_protected_without_proved_replacement(monkeypatch) -> None:
    direct = _direct_event("A")
    accepted = _derived_event("B", 2)
    blocker = {
        "street": "preflop",
        "actor": "C",
        "action_order_index": 2,
        "current_bet": 100,
        "actor_contribution": 0,
        "blocker": True,
    }
    hand = {}
    _publish_rebuild(hand, events=[direct, accepted], blockers=[blocker])

    def loses_accepted(target, **_kwargs):
        return _publish_rebuild(
            target,
            events=[direct, _derived_event("C", 3)],
            blockers=[],
        )

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        loses_accepted,
    )
    audit = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[]
    )

    assert audit["status"] == "REJECTED_NON_MONOTONIC"
    assert audit["stop_reason"] == "ACCEPTED_EVENT_REGRESSION"
    assert "previous_primary_events_lost" in audit["decision_reasons"]
    assert hand["primary_betting_events"] == [direct, accepted]


def test_blocker_inside_accepted_tail_rejects_invalid_hybrid_timeline(monkeypatch) -> None:
    direct = _direct_event("A")
    blocker = {
        "street": "preflop",
        "actor": "B",
        "action_order_index": 1,
        "current_bet": 100,
        "actor_contribution": 0,
        "blocker": True,
    }
    hand = {}
    _publish_rebuild(hand, events=[direct], blockers=[blocker])

    def invalid_hybrid(target, **_kwargs):
        return _publish_rebuild(
            target,
            events=[direct, _derived_event("C", 3)],
            blockers=[blocker],
        )

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        invalid_hybrid,
    )
    audit = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[]
    )

    assert audit["status"] == "REJECTED_NON_MONOTONIC"
    assert audit["stop_reason"] == "BLOCKER_REGRESSION"
    assert "blocker_inside_accepted_timeline" in audit["decision_reasons"]
    assert hand["primary_betting_events"] == [direct]


def test_repeated_reconstruction_is_idempotent(monkeypatch) -> None:
    direct = _direct_event("A")
    recovered = _derived_event("B", 2)
    initial_blocker = {
        "street": "preflop",
        "actor": "B",
        "action_order_index": 1,
        "current_bet": 100,
        "actor_contribution": 0,
        "blocker": True,
    }
    stable_blocker = {
        "street": "flop",
        "actor": "C",
        "action_order_index": 2,
        "current_bet": 0,
        "actor_contribution": 0,
        "blocker": True,
    }
    hand = {}
    _publish_rebuild(hand, events=[direct], blockers=[initial_blocker])

    def stable_rebuild(target, **_kwargs):
        return _publish_rebuild(
            target,
            events=[direct, recovered],
            blockers=[stable_blocker],
        )

    monkeypatch.setattr(
        "app.poker.primary_betting.apply_primary_betting_reconstruction",
        stable_rebuild,
    )
    first = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[]
    )
    stable_events = deepcopy(hand["primary_betting_events"])
    stable_slots = deepcopy(
        hand["primary_betting_report"]["mandatory_missing_action_slots"]
    )
    second = reconcile_primary_betting_after_canonical_inference(
        hand, anchors=[]
    )

    assert first["status"] == "ACCEPTED"
    assert second["stop_reason"] == "NO_PROGRESS"
    assert hand["primary_betting_events"] == stable_events
    assert len(hand["primary_betting_events"]) == 2
    assert hand["primary_betting_report"]["mandatory_missing_action_slots"] == stable_slots
    assert len(stable_slots) == 1


def test_accepted_event_resolves_only_its_exact_stale_blocker() -> None:
    first = {
        **_direct_event("A"),
        "current_bet_before": 100,
        "previous_street_contribution": 0,
    }
    second = {
        **_derived_event("B", 2),
        "current_bet_before": 100,
        "previous_street_contribution": 0,
    }
    stale = {
        "street": "preflop",
        "actor": "B",
        "seat": 2,
        "action_order_index": 1,
        "current_bet": 100,
        "actor_contribution": 0,
        "blocker": True,
        "missing_evidence_requirements": [{"fact": "sizing"}],
    }
    downstream = {
        "street": "flop",
        "actor": "C",
        "seat": 3,
        "action_order_index": 2,
        "current_bet": 0,
        "actor_contribution": 0,
        "blocker": True,
    }
    report = {
        "events": [first, second],
        "mandatory_missing_action_slots": [stale, downstream],
    }

    audit = _reconcile_primary_slots_with_accepted_events(report)

    assert audit["resolved_count"] == 1
    assert report["mandatory_missing_action_slots"][0]["blocker"] is False
    assert report["mandatory_missing_action_slots"][0]["resolution_status"] == "SUPPORTED"
    assert report["mandatory_missing_action_slots"][0]["missing_evidence_requirements"] == []
    assert report["mandatory_missing_action_slots"][1] == downstream

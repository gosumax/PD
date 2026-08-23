from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.poker.shadow_validation import (
    BettingRound,
    ContributionLedger,
    PokerDomLexicon,
    ShadowPokerValidator,
)
from app.poker.shadow_validation.lexicon import LexiconContext
from app.poker.shadow_validation.models import (
    SemanticType,
    ShadowHandState,
    ValidationStatus,
)
from scripts.run_shadow_validation_smoke import build_report


def event(
    index: int,
    event_type: str,
    *,
    actor: str | None = None,
    amount: int | None = None,
    street: str = "preflop",
    raw: str = "",
) -> dict:
    return {
        "event_type": event_type,
        "actor": actor,
        "actor_resolved": actor is not None,
        "amount": amount,
        "street": street,
        "source": {
            "event_index": index,
            "source_frame_index": index * 20,
            "raw_line": raw,
            "normalized_line": raw,
        },
    }


def fresh_round(
    players=("A", "B"),
    *,
    street: str = "preflop",
    stack: int = 10**9,
    order: bool = True,
) -> BettingRound:
    model = BettingRound(
        players,
        street=street,
        stacks={player: stack for player in players},
        action_order=players,
        enforce_action_order=order,
        minimum_open_size=100,
    )
    if street == "preflop":
        model.observe_forced_bet(SemanticType.BIG_BLIND, players[-1], 100)
    return model


def raise_chain(
    *,
    n_bet: int,
    street: str = "preflop",
    finish: str = "call",
    over_15: bool = False,
) -> tuple[BettingRound, list]:
    model = fresh_round(street=street, stack=10**12)
    results = []
    current_target = 100 if street == "preflop" else 0
    if street != "preflop":
        result = model.apply(SemanticType.BET, "A", 100)
        results.append(result)
        current_target = 100
        next_actor = "B"
        aggression = 1
    else:
        next_actor = "A"
        aggression = 0

    target_aggression = n_bet - 1 if street == "preflop" else n_bet
    while aggression < target_aggression:
        current_target += 100
        result = model.apply(SemanticType.RAISE_TO, next_actor, current_target)
        results.append(result)
        assert result.status is ValidationStatus.SUPPORTED
        aggression += 1
        next_actor = "B" if next_actor == "A" else "A"

    responder = next_actor
    if finish == "call":
        owed = model.current_target - model.players[responder].street_contribution
        results.append(model.apply(SemanticType.CALL, responder, owed))
    elif finish == "fold":
        results.append(model.apply(SemanticType.FOLD, responder))
    elif finish == "all_in":
        required = model.current_target - model.players[responder].street_contribution
        model.players[responder].stack_remaining = required
        results.append(model.apply(SemanticType.CALL_ALL_IN, responder, required))
    return model, results


def test_fold_actor_cannot_act_later() -> None:
    model = fresh_round()
    assert model.apply(SemanticType.FOLD, "A").status is ValidationStatus.SUPPORTED
    later = model.apply(SemanticType.CALL, "A", 100)
    assert later.status is ValidationStatus.CONTRADICTED
    assert later.contradictions[0]["code"] == "action_after_betting_round_closed"


def test_impossible_post_fold_action_is_contradicted_before_round_closure() -> None:
    model = fresh_round(("A", "B", "C"), order=False)
    model.apply(SemanticType.FOLD, "A")
    later = model.apply(SemanticType.RAISE_TO, "A", 300)
    assert later.status is ValidationStatus.CONTRADICTED
    assert any(row["code"] == "action_from_folded_player" for row in later.contradictions)


def test_check_facing_bet_is_contradiction() -> None:
    model = fresh_round(street="flop")
    model.apply(SemanticType.BET, "A", 500)
    result = model.apply(SemanticType.CHECK, "B")
    assert result.status is ValidationStatus.CONTRADICTED
    assert any(row["code"] == "check_facing_bet" for row in result.contradictions)


def test_legal_call_math_uses_added_amount() -> None:
    model = fresh_round()
    model.players["A"].street_contribution = 9_300
    model.players["A"].total_hand_contribution = 9_300
    model.current_target = 20_907
    model.pending_responders = {"A"}
    result = model.apply(SemanticType.CALL, "A", 11_607)
    assert result.status is ValidationStatus.SUPPORTED
    assert result.contribution_after == 20_907
    assert "call_math:20907-9300=11607" in result.evidence


def test_legal_raise_to_math_uses_final_street_contribution() -> None:
    model = fresh_round()
    result = model.apply(SemanticType.RAISE_TO, "A", 300)
    assert result.status is ValidationStatus.SUPPORTED
    assert result.target_after == 300
    assert result.contribution_after == 300


@pytest.mark.parametrize(
    ("actor_value", "matched", "returned"),
    [(36_800, 10_000, 26_800), (249_400, 243_350, 6_050)],
)
def test_uncalled_return_math(actor_value: int, matched: int, returned: int) -> None:
    ledger = ContributionLedger(["A", "B"])
    ledger.record_action(actor="A", street="preflop", contribution_before=0, contribution_after=actor_value)
    ledger.record_action(actor="B", street="preflop", contribution_before=0, contribution_after=matched)
    assert ledger.validate_return("A", returned, "preflop")["supported"] is True


def test_full_returned_river_bet() -> None:
    ledger = ContributionLedger(["A", "B"])
    ledger.record_action(actor="A", street="river", contribution_before=0, contribution_after=56_000)
    assert ledger.validate_return("A", 56_000, "river")["supported"] is True


@pytest.mark.parametrize("street", ["preflop", "flop", "turn"])
def test_all_in_lock_after_every_response_is_complete(street: str) -> None:
    model = fresh_round(street=street, stack=1_000)
    if street == "preflop":
        # A open-shoves; B's short call exhausts the only other stack.
        model.players["A"].stack_remaining = 900
        first = model.apply(SemanticType.RAISE_TO_ALL_IN, "A", 900)
    else:
        model.players["A"].stack_remaining = 900
        first = model.apply(SemanticType.BET_ALL_IN, "A", 900)
    assert first.all_in_lock is False
    required = model.current_target - model.players["B"].street_contribution
    model.players["B"].stack_remaining = required
    last = model.apply(SemanticType.CALL_ALL_IN, "B", required)
    assert last.status is ValidationStatus.SUPPORTED
    assert last.betting_round_closed is True
    assert last.all_in_lock is True


def test_pending_responder_prevents_premature_all_in_lock() -> None:
    model = fresh_round(("A", "B", "C"), street="flop", stack=1_000, order=False)
    model.players["A"].stack_remaining = 500
    first = model.apply(SemanticType.BET_ALL_IN, "A", 500)
    model.players["B"].stack_remaining = 500
    second = model.apply(SemanticType.CALL_ALL_IN, "B", 500)
    assert first.all_in_lock is False
    assert second.all_in_lock is False
    assert second.pending_after == ("C",)


def test_all_fold_after_all_in_reaches_result_not_runout() -> None:
    model = fresh_round(("A", "B", "C"), street="flop", order=False)
    model.players["A"].stack_remaining = 500
    model.apply(SemanticType.BET_ALL_IN, "A", 500)
    model.apply(SemanticType.FOLD, "B")
    result = model.apply(SemanticType.FOLD, "C")
    assert result.hand_result is True
    assert result.all_in_lock is False


def test_service_events_leave_betting_state_unchanged_and_keep_chronology() -> None:
    validator = ShadowPokerValidator(enforce_action_order=False)
    rows = [
        event(1, "street_flop", street="flop"),
        event(2, "timebank", actor="A", street="flop", raw="A использует резерв времени"),
        event(3, "reconnect_wait", actor="B", street="flop", raw="Ожидаем, пока B восстанавливает связь"),
    ]
    report = validator.validate_events(rows, participants=["A", "B"])
    service = report["events"][1:]
    assert service[0]["betting_before"] == service[0]["betting_after"]
    assert service[1]["betting_before"] == service[1]["betting_after"]
    assert [row["chronology_index"] for row in report["events"]] == [1, 2, 3]


def test_split_pot_keeps_two_payouts_for_one_main_pot() -> None:
    ledger = ContributionLedger(["A", "B"])
    ledger.record_action(actor="A", street="preflop", contribution_before=0, contribution_after=9_200)
    ledger.record_action(actor="B", street="preflop", contribution_before=0, contribution_after=9_200)
    ledger.record_payout(actor="A", amount=9_200, pot="main")
    ledger.record_payout(actor="B", amount=9_200, pot="main")
    payload = ledger.public()
    assert len(payload["payouts"]["main"]) == 2
    assert payload["payout_matches_contributions"] is True


def test_missing_ante_is_diagnostic_only_and_not_synthesized() -> None:
    validator = ShadowPokerValidator(enforce_action_order=False)
    rows = [event(i, "posts_ante", actor=f"P{i}", amount=300) for i in range(1, 8)]
    rows += [
        event(8, "posts_small_blind", actor="P1", amount=1_250),
        event(9, "posts_big_blind", actor="P2", amount=2_500),
        event(10, "folds", actor="P3"),
    ]
    report = validator.validate_events(rows, participants=[f"P{i}" for i in range(1, 9)], expected_ante_count=8)
    diagnostic = next(row for row in report["diagnostics"] if row["code"] == "expected_forced_bet_missing")
    assert diagnostic["missing"] == 1
    assert diagnostic["synthetic_events_created"] == 0
    assert len(report["events"]) == len(rows)


def test_normal_open_three_bet_call() -> None:
    model = fresh_round()
    assert model.apply(SemanticType.RAISE_TO, "A", 300).status is ValidationStatus.SUPPORTED
    assert model.apply(SemanticType.RAISE_TO, "B", 500).status is ValidationStatus.SUPPORTED
    result = model.apply(SemanticType.CALL, "A", 200)
    assert result.status is ValidationStatus.SUPPORTED
    assert result.betting_round_closed is True


def test_preflop_folds_to_winner_family() -> None:
    model = fresh_round(("A", "B", "C"), order=False)
    model.apply(SemanticType.FOLD, "A")
    result = model.apply(SemanticType.FOLD, "B")
    assert result.hand_result is True
    assert model.live_players == {"C"}


def test_preflop_limp_and_multi_limp_family_closes_on_bb_check() -> None:
    model = fresh_round(("A", "B", "C"))
    assert model.apply(SemanticType.CALL, "A", 100).status is ValidationStatus.SUPPORTED
    assert model.apply(SemanticType.CALL, "B", 100).status is ValidationStatus.SUPPORTED
    result = model.apply(SemanticType.CHECK, "C")
    assert result.status is ValidationStatus.SUPPORTED
    assert result.betting_round_closed is True


def test_preflop_open_multi_call_family() -> None:
    model = fresh_round(("A", "B", "C"))
    model.apply(SemanticType.RAISE_TO, "A", 300)
    model.apply(SemanticType.CALL, "B", 300)
    result = model.apply(SemanticType.CALL, "C", 200)
    assert result.status is ValidationStatus.SUPPORTED
    assert result.betting_round_closed is True


def test_preflop_limp_raise_call_family() -> None:
    model = fresh_round(("A", "B", "C"))
    model.apply(SemanticType.CALL, "A", 100)
    model.apply(SemanticType.RAISE_TO, "B", 300)
    model.apply(SemanticType.FOLD, "C")
    result = model.apply(SemanticType.CALL, "A", 200)
    assert result.status is ValidationStatus.SUPPORTED
    assert result.betting_round_closed is True


@pytest.mark.parametrize("street", ["flop", "turn", "river"])
def test_postflop_all_checks_family(street: str) -> None:
    model = fresh_round(street=street)
    model.apply(SemanticType.CHECK, "A")
    result = model.apply(SemanticType.CHECK, "B")
    assert result.status is ValidationStatus.SUPPORTED
    assert result.betting_round_closed is True


@pytest.mark.parametrize("n_bet", range(5, 16))
def test_preflop_5bet_through_15bet_are_accepted(n_bet: int) -> None:
    model, results = raise_chain(n_bet=n_bet, finish="call")
    assert all(result.status is ValidationStatus.SUPPORTED for result in results)
    assert model.aggression_depth == n_bet - 1
    assert model.public()["preflop_n_bet"] == n_bet


@pytest.mark.parametrize("finish", ["fold", "call", "all_in"])
def test_preflop_15bet_legal_terminal_actions(finish: str) -> None:
    model, results = raise_chain(n_bet=15, finish=finish)
    assert all(result.status is ValidationStatus.SUPPORTED for result in results)
    assert results[-1].betting_round_closed is True


def test_no_hardcoded_max_raise_depth_above_15bet() -> None:
    model, results = raise_chain(n_bet=31, finish="call")
    assert all(result.status is ValidationStatus.SUPPORTED for result in results)
    assert model.public()["preflop_n_bet"] == 31


@pytest.mark.parametrize("street", ["flop", "turn", "river"])
@pytest.mark.parametrize(("raises", "finish"), [(5, "call"), (10, "fold")])
def test_postflop_repeated_raises_on_every_street(street: str, raises: int, finish: str) -> None:
    model, results = raise_chain(n_bet=raises + 1, street=street, finish=finish)
    assert all(result.status is ValidationStatus.SUPPORTED for result in results)
    assert model.aggression_depth == raises + 1
    assert results[-1].betting_round_closed is True


def test_postflop_arbitrary_raise_depth_ending_all_in() -> None:
    model, results = raise_chain(n_bet=23, street="river", finish="all_in")
    assert all(result.status is ValidationStatus.SUPPORTED for result in results)
    assert model.aggression_depth == 23


def test_multiway_repeated_raise_response_cycle() -> None:
    model = fresh_round(("A", "B", "C", "D"), street="flop", stack=10**9, order=False)
    actions = [
        (SemanticType.BET, "A", 100),
        (SemanticType.CALL, "B", 100),
        (SemanticType.RAISE_TO, "C", 200),
        (SemanticType.CALL, "D", 200),
        (SemanticType.RAISE_TO, "A", 300),
        (SemanticType.FOLD, "B", None),
        (SemanticType.RAISE_TO, "C", 400),
        (SemanticType.CALL, "D", 200),
        (SemanticType.RAISE_TO_ALL_IN, "A", 500),
        (SemanticType.CALL, "C", 100),
        (SemanticType.FOLD, "D", None),
    ]
    model.players["A"].stack_remaining = 500
    results = []
    for semantic, actor, amount in actions:
        if semantic is SemanticType.RAISE_TO_ALL_IN:
            model.players[actor].stack_remaining = int(amount) - model.players[actor].street_contribution
        results.append(model.apply(semantic, actor, amount))
    assert all(result.status is ValidationStatus.SUPPORTED for result in results)
    assert results[-1].betting_round_closed is True
    assert model.aggression_depth == 5


def test_short_all_in_does_not_reopen_raise_rights() -> None:
    model = fresh_round(("A", "B", "C"), stack=1_000, order=False)
    model.apply(SemanticType.RAISE_TO, "A", 300)
    model.apply(SemanticType.CALL, "B", 300)
    # C already has the 100-chip big blind in the street contribution, so a
    # raise-to 400 exhausts exactly 300 remaining chips.
    model.players["C"].stack_remaining = 300
    short = model.apply(SemanticType.RAISE_TO_ALL_IN, "C", 400)
    assert short.short_all_in is True
    assert {"A", "B"} <= model.reopen_blocked
    illegal = model.apply(SemanticType.RAISE_TO, "A", 700)
    assert illegal.status is ValidationStatus.CONTRADICTED
    assert any(row["code"] == "short_all_in_did_not_reopen_action" for row in illegal.contradictions)


def test_pot_accounting_real_proof_case() -> None:
    ledger = ContributionLedger([f"P{i}" for i in range(1, 9)])
    for actor in ledger.entries:
        ledger.record_forced(SemanticType.ANTE, actor, 300)
    ledger.record_forced(SemanticType.SMALL_BLIND, "P1", 1_250)
    ledger.record_forced(SemanticType.BIG_BLIND, "P2", 2_500)
    ledger.record_action(actor="P3", street="preflop", contribution_before=0, contribution_after=5_250)
    ledger.record_action(actor="P4", street="preflop", contribution_before=0, contribution_after=29_495)
    ledger.record_action(actor="P5", street="preflop", contribution_before=0, contribution_after=243_350)
    ledger.record_action(actor="P6", street="preflop", contribution_before=0, contribution_after=249_400)
    assert ledger.validate_return("P6", 6_050, "preflop")["supported"] is True
    ledger.record_return("P6", 6_050)
    assert ledger.total_pot == 527_595
    ledger.record_payout(actor="P5", amount=527_595)
    assert ledger.public()["payout_matches_contributions"] is True


def test_side_pot_foundation_supports_n_eligibility_sets() -> None:
    ledger = ContributionLedger(["A", "B", "C", "D"])
    for actor, contribution in {"A": 100, "B": 200, "C": 300, "D": 300}.items():
        ledger.record_action(actor=actor, street="preflop", contribution_before=0, contribution_after=contribution)
    pots = ledger.pot_slices(folded_players=["D"])
    assert [pot["pot_id"] for pot in pots] == ["main", "side_1", "side_2"]
    assert pots[0]["eligible_players"] == ["A", "B", "C"]
    assert pots[2]["eligible_players"] == ["C"]


def test_fuzzy_lexicon_recovers_split_all_in_raise_and_preserves_raw() -> None:
    raw = "dIlls повышает до 83 146 и\nидёт ва-банк"
    match = PokerDomLexicon().classify(
        raw,
        roster=["dIlls"],
        context=LexiconContext(hand_state=ShadowHandState.PREFLOP, actor_can_act=True, aggression_possible=True),
    )
    assert match.raw_ocr == raw
    assert match.amount == 83_146
    assert match.candidates[0].semantic_type is SemanticType.RAISE_TO_ALL_IN


def test_h3_frame_2540_favors_raise_all_in_but_state_contradicts_action() -> None:
    raw = "[23:07] @ linkinil noebwaer go 79 592 u ugér Ba-6aHK"
    validator = ShadowPokerValidator(enforce_action_order=False)
    rows = [
        event(1, "posts_small_blind", actor="linkinil", amount=1_250),
        event(2, "posts_big_blind", actor="B", amount=2_500),
        event(3, "folds", actor="linkinil"),
        event(4, "street_flop", street="flop"),
        event(127, "raises_to", actor="linkinil", amount=79_592, street="flop", raw=raw),
    ]
    rows[-1]["source"]["source_frame_index"] = 2540
    report = validator.validate_events(rows, participants=["linkinil", "B"])
    target = report["events"][-1]
    assert target["raw_ocr"] == raw
    assert target["semantic_candidates"][0]["semantic_type"] == "RAISE_TO_ALL_IN"
    assert target["canonical_event"]["semantic_type"] == "RAISE_TO"
    assert target["status"] == "CONTRADICTED"
    codes = {row["code"] for row in target["contradictions"]}
    assert "action_from_folded_player" in codes or "action_after_betting_round_closed" in codes


def test_all_in_lock_enters_runout_and_accepts_board_without_player_actions() -> None:
    validator = ShadowPokerValidator(enforce_action_order=False)
    rows = [
        event(1, "posts_big_blind", actor="B", amount=100),
        event(2, "raises_to_all_in", actor="A", amount=1_000),
        event(3, "calls_all_in", actor="B", amount=900),
        event(4, "street_flop", street="flop"),
        event(5, "street_turn", street="turn"),
        event(6, "street_river", street="river"),
    ]
    report = validator.validate_events(
        rows,
        participants=["A", "B"],
        stacks={"A": 1_000, "B": 1_000},
    )
    assert report["events"][2]["action_validation"]["all_in_lock"] is True
    assert [report["events"][index]["state_after"] for index in (3, 4, 5)] == [
        "RUNOUT", "RUNOUT", "RUNOUT"
    ]
    assert not any(
        item["code"] == "street_before_pending_responses_complete"
        for row in report["events"][3:]
        for item in row["contradictions"]
    )


def test_shows_hand_and_best_five_are_separate_payload_kinds() -> None:
    validator = ShadowPokerValidator(enforce_action_order=False)
    rows = [
        event(1, "shows_hand", actor="A", street="showdown"),
        event(2, "shows_combination", actor="A", street="showdown"),
    ]
    report = validator.validate_events(rows, participants=["A", "B"])
    assert [row["card_payload_kind"] for row in report["events"]] == [
        "HOLE_CARDS", "BEST_FIVE"
    ]


def test_previous_river_to_new_hand_resets_state() -> None:
    validator = ShadowPokerValidator(enforce_action_order=False)
    rows = [
        event(1, "street_flop", street="flop"),
        event(2, "street_turn", street="turn"),
        event(3, "street_river", street="river"),
        event(4, "new_hand"),
        event(5, "posts_big_blind", actor="B", amount=100),
    ]
    report = validator.validate_events(rows, participants=["A", "B"])
    assert report["state"]["reset_count"] == 1
    assert report["state"]["current_street"] == "preflop"
    assert report["events"][3]["state_after"] == "HAND_INIT"


def test_board_consistency_foundation_reports_prefix_conflict() -> None:
    validator = ShadowPokerValidator(enforce_action_order=False)
    flop = event(1, "street_flop", street="flop")
    flop["cards"] = ["As", "Kd", "Qc"]
    turn = event(2, "street_turn", street="turn")
    turn["cards"] = ["As", "Kd", "Jh", "2c"]
    report = validator.validate_events([flop, turn], participants=["A", "B"])
    assert any(
        row["code"] == "board_turn_prefix_conflict"
        for row in report["events"][1]["contradictions"]
    )


def test_full_smoke_artifact_shadow_run_does_not_mutate_production() -> None:
    path = Path("debug/smoke02_street_chronology_pass.json")
    if not path.is_file():
        pytest.skip("real smoke artifact is not present")
    smoke = json.loads(path.read_text(encoding="utf-8"))
    report = build_report(smoke)
    assert report["production_regression"]["unchanged_in_memory"] is True
    assert report["production_invariants"] == {
        "technical_hand_epochs": 5,
        "assembled_real_hands": 4,
        "street_chronology": [
            {"hand_ordinal": 1, "streets": []},
            {"hand_ordinal": 2, "streets": ["flop", "turn"]},
            {"hand_ordinal": 3, "streets": ["flop", "turn", "river"]},
            {"hand_ordinal": 4, "streets": ["flop"]},
        ],
        "preflop_rejected": 0,
        "duplicates_suppressed": 0,
        "conflicts": 0,
        "gpt_api_calls": 0,
    }
    assert report["h3_frame_2540"]["top_candidate"]["semantic_type"] == "RAISE_TO_ALL_IN"
    assert report["h3_frame_2540"]["production_classification_changed"] is False

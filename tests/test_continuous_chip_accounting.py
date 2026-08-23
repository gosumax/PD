from __future__ import annotations

from copy import deepcopy

import pytest

from app.poker.shadow_validation import (
    AmountInferenceEngine,
    CheckpointPolicy,
    ContinuousChipAccountingEngine,
    MathStatus,
)
from app.poker.shadow_validation.models import SemanticType, ValidationStatus


def event(
    index: int,
    event_type: str,
    *,
    actor: str | None = None,
    amount: int | None = None,
    street: str = "preflop",
    frame: int | None = None,
    raw: str = "",
) -> dict:
    return {
        "event_type": event_type,
        "actor": actor,
        "amount": amount,
        "street": street,
        "source": {
            "event_index": index,
            "source_frame_index": frame if frame is not None else index * 20,
            "raw_line": raw,
            "normalized_line": raw,
        },
    }


def hand(
    hand_id: str,
    stacks: dict[str, int],
    events: list[dict],
    *,
    seats: dict[int, str] | None = None,
    closed: bool = False,
) -> dict:
    seat_map = seats or {index: actor for index, actor in enumerate(stacks, 1)}
    return {
        "hand_id": hand_id,
        "seat_map": seat_map,
        "active_players_at_hand_start": list(seat_map.values()),
        "starting_stacks": dict(stacks),
        "hh_like_canonical_order": [
            {"section": "fixture", "event": deepcopy(row)} for row in events
        ],
        "lifecycle": {"hand_closed": bool(closed)},
    }


@pytest.mark.parametrize(
    ("event_type", "amount", "field"),
    [
        ("posts_ante", 300, "ante_contribution"),
        ("posts_small_blind", 1_250, "small_blind_contribution"),
        ("posts_big_blind", 2_500, "big_blind_contribution"),
    ],
)
def test_forced_bets_decrease_known_stack_exactly(
    event_type: str, amount: int, field: str
) -> None:
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("forced", {"A": 100_000, "B": 100_000}, [event(1, event_type, actor="A", amount=amount)]),
        completed=False,
    )
    player = report["players"]["A"]
    assert player["predicted_ending_stack"] == 100_000 - amount
    assert player[field] == amount
    assert report["chip_conservation"]["matches"] is True


def test_ante_and_small_blind_example_ends_at_98450() -> None:
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand(
            "forced-combined",
            {"A": 100_000, "B": 100_000},
            [
                event(1, "posts_ante", actor="A", amount=300),
                event(2, "posts_small_blind", actor="A", amount=1_250),
            ],
        ),
        completed=False,
    )
    assert report["players"]["A"]["predicted_ending_stack"] == 98_450


def test_call_amount_is_additional_chips() -> None:
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand(
            "call",
            {"A": 1_000, "B": 1_000},
            [
                event(1, "posts_big_blind", actor="B", amount=100),
                event(2, "calls", actor="A", amount=100),
            ],
        ),
        completed=False,
    )
    assert report["players"]["A"]["preflop_contribution"] == 100
    assert report["players"]["A"]["current_stack"] == 900


def test_raise_to_subtracts_only_difference_from_existing_contribution() -> None:
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand(
            "raise-to",
            {"A": 1_000, "B": 1_000},
            [
                event(1, "posts_small_blind", actor="A", amount=50),
                event(2, "posts_big_blind", actor="B", amount=100),
                event(3, "raises_to", actor="A", amount=300),
            ],
        ),
        completed=False,
    )
    player = report["players"]["A"]
    assert player["preflop_contribution"] == 300
    assert player["current_stack"] == 700
    raise_row = report["events"][2]
    assert raise_row["applied_delta"] == -250


def test_repeated_raises_preserve_accumulated_contribution() -> None:
    rows = [
        event(1, "posts_big_blind", actor="B", amount=100),
        event(2, "raises_to", actor="A", amount=300),
        event(3, "raises_to", actor="B", amount=500),
        event(4, "raises_to", actor="A", amount=700),
    ]
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("raises", {"A": 10_000, "B": 10_000}, rows), completed=False
    )
    assert report["players"]["A"]["preflop_contribution"] == 700
    assert report["players"]["B"]["preflop_contribution"] == 500
    assert report["players"]["A"]["current_stack"] == 9_300


@pytest.mark.parametrize("n_bet", [15, 31])
def test_arbitrary_raise_depth_keeps_exact_chip_math(n_bet: int) -> None:
    rows = [event(1, "posts_big_blind", actor="B", amount=100)]
    actor = "A"
    target = 100
    for index in range(1, n_bet):
        target += 100
        rows.append(event(index + 1, "raises_to", actor=actor, amount=target))
        actor = "B" if actor == "A" else "A"
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("deep", {"A": 1_000_000, "B": 1_000_000}, rows), completed=False
    )
    last_actor = rows[-1]["actor"]
    assert report["players"][last_actor]["preflop_contribution"] == target
    assert report["formal_validation_summary"]["raw_evidence_preserved"] is True


def test_postflop_repeated_raises_use_fresh_street_contributions() -> None:
    rows = [
        event(1, "posts_big_blind", actor="B", amount=100),
        event(2, "calls", actor="A", amount=100),
        event(3, "checks", actor="B"),
        event(4, "street_flop", street="flop"),
        event(5, "bets", actor="A", amount=100, street="flop"),
        event(6, "raises_to", actor="B", amount=300, street="flop"),
        event(7, "raises_to", actor="A", amount=600, street="flop"),
    ]
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("postflop", {"A": 10_000, "B": 10_000}, rows), completed=False
    )
    assert report["players"]["A"]["preflop_contribution"] == 100
    assert report["players"]["A"]["flop_contribution"] == 600
    assert report["players"]["B"]["flop_contribution"] == 300


def test_mathematical_stack_exhaustion_marks_all_in() -> None:
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand(
            "all-in",
            {"A": 1_000, "B": 1_000},
            [
                event(1, "posts_big_blind", actor="B", amount=100),
                event(2, "raises_to", actor="A", amount=1_000),
            ],
        ),
        completed=False,
    )
    assert report["players"]["A"]["current_stack"] == 0
    assert report["players"]["A"]["mathematically_all_in"] is True
    assert report["raw_canonical_production_unchanged"] is True


def test_short_all_in_uses_only_remaining_stack() -> None:
    rows = [
        event(1, "posts_big_blind", actor="C", amount=100),
        event(2, "raises_to", actor="A", amount=300),
        event(3, "calls", actor="B", amount=300),
        event(4, "raises_to_all_in", actor="C", amount=400),
    ]
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("short", {"A": 2_000, "B": 2_000, "C": 400}, rows), completed=False
    )
    assert report["players"]["C"]["current_stack"] == 0
    assert report["players"]["C"]["effective_contribution"] == 400


def test_uncalled_return_increases_stack_and_reduces_effective_contribution() -> None:
    rows = [
        event(1, "posts_big_blind", actor="B", amount=10_000),
        event(2, "raises_to", actor="A", amount=36_800),
        event(3, "folds", actor="B"),
        event(4, "uncalled_bet_returned", actor="A", amount=26_800),
    ]
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("return", {"A": 100_000, "B": 100_000}, rows), completed=False
    )
    player = report["players"]["A"]
    assert player["returned_chips"] == 26_800
    assert player["effective_contribution"] == 10_000
    assert player["current_stack"] == 90_000


def test_uncalled_return_uses_its_source_street_after_later_board_marker() -> None:
    rows = [
        event(1, "posts_big_blind", actor="B", amount=100),
        event(2, "raises_to", actor="A", amount=300),
        event(3, "folds", actor="B"),
        # Settlement is tail-sorted in the production projection, so a board
        # marker can precede a return that still belongs to preflop.
        event(4, "street_flop", street="flop"),
        event(5, "uncalled_bet_returned", actor="A", amount=200, street="preflop"),
    ]

    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("return-after-marker", {"A": 1_000, "B": 1_000}, rows),
        completed=False,
    )

    returned = next(
        row for row in report["events"]
        if row["semantic_type"] == SemanticType.UNCALLED_RETURN.value
    )
    assert returned["formal_status"] == ValidationStatus.SUPPORTED.value
    assert returned["applied_delta"] == 200
    assert report["accounting"]["total_returns"] == 200
    assert report["players"]["A"]["current_stack"] == 900
    assert not any(
        row["code"] == "uncalled_return_mismatch"
        for row in report["diagnostics"]
    )


def test_full_river_bet_can_be_returned() -> None:
    rows = [
        event(1, "posts_big_blind", actor="B", amount=100),
        event(2, "calls", actor="A", amount=100),
        event(3, "checks", actor="B"),
        event(4, "street_flop", street="flop"),
        event(5, "checks", actor="A", street="flop"),
        event(6, "checks", actor="B", street="flop"),
        event(7, "street_turn", street="turn"),
        event(8, "checks", actor="A", street="turn"),
        event(9, "checks", actor="B", street="turn"),
        event(10, "street_river", street="river"),
        event(11, "bets", actor="A", amount=56_000, street="river"),
        event(12, "folds", actor="B", street="river"),
        event(13, "uncalled_bet_returned", actor="A", amount=56_000, street="river"),
    ]
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("river-return", {"A": 100_000, "B": 100_000}, rows), completed=False
    )
    assert report["players"]["A"]["river_contribution"] == 56_000
    assert report["players"]["A"]["returned_chips"] == 56_000
    assert report["players"]["A"]["current_stack"] == 99_900


def test_winner_payout_increases_ending_stack() -> None:
    rows = [
        event(1, "posts_small_blind", actor="A", amount=50),
        event(2, "posts_big_blind", actor="B", amount=100),
        event(3, "folds", actor="A"),
        event(4, "collected_main_pot", actor="B", amount=150),
    ]
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("winner", {"A": 1_000, "B": 1_000}, rows), completed=False
    )
    assert report["players"]["B"]["current_stack"] == 1_050
    assert report["accounting"]["payout_matches_net_pot"] is True


def test_real_h1_complete_chip_stream_closes_and_produces_trusted_endings() -> None:
    stacks = {
        "zwing79": 116_264,
        "easybro": 125_200,
        "damir6635": 61_973,
        "veteran51": 123_003,
        "igOSUMaxme": 68_058,
        "ibraO5ru": 289_687,
        "linkinil": 78_342,
        "bsstxt": 70_034,
    }
    rows = [
        *[
            event(index, "posts_ante", actor=actor, amount=300)
            for index, actor in enumerate(stacks, 1)
        ],
        event(9, "posts_small_blind", actor="igOSUMaxme", amount=1_250),
        event(10, "posts_big_blind", actor="ibraO5ru", amount=2_500),
        event(11, "raises_to", actor="bsstxt", amount=7_500),
        event(12, "uncalled_bet_returned", actor="bsstxt", amount=5_000),
        event(13, "collected_main_pot", actor="bsstxt", amount=8_650),
    ]

    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("real-h1", stacks, rows), completed=False
    )

    accounting = report["accounting"]
    assert report["math_status"] == MathStatus.MATH_CLOSED.value
    assert accounting["gross_contributions"] == 13_650
    assert accounting["total_returns"] == 5_000
    assert accounting["net_pot"] == 8_650
    assert accounting["payout_total"] == 8_650
    assert accounting["outstanding_pot"] == 0
    assert accounting["payout_matches_net_pot"] is True
    assert report["chip_conservation"]["matches"] is True
    assert report["players"]["bsstxt"]["predicted_ending_stack"] == 75_884
    assert report["carry_forward"]["safe"] is True


def test_real_h2_observed_full_chain_closes_at_39166() -> None:
    players = [
        "damir6635",
        "veteran51",
        "igOSUMaxme",
        "ibra05ru",
        "linkinil",
        "bsstxt",
        "zwing79",
        "easybro",
    ]
    rows = [
        *[
            event(index, "posts_ante", actor=actor, amount=300)
            for index, actor in enumerate(players, 1)
        ],
        event(9, "posts_small_blind", actor="ibra05ru", amount=1_250),
        event(10, "posts_big_blind", actor="linkinil", amount=2_500),
        event(11, "folds", actor="bsstxt"),
        event(12, "folds", actor="zwing79"),
        event(13, "folds", actor="easybro"),
        event(14, "raises_to", actor="damir6635", amount=5_000),
        event(15, "folds", actor="veteran51"),
        event(16, "calls", actor="igOSUMaxme", amount=5_000),
        event(17, "folds", actor="ibra05ru"),
        event(18, "calls", actor="linkinil", amount=2_500),
        event(19, "street_flop", street="flop"),
        event(20, "checks", actor="linkinil", street="flop"),
        event(21, "checks", actor="damir6635", street="flop"),
        event(22, "bets", actor="igOSUMaxme", amount=10_258, street="flop"),
        event(23, "calls", actor="linkinil", amount=10_258, street="flop"),
        event(24, "folds", actor="damir6635", street="flop"),
        event(25, "street_turn", street="turn"),
        event(26, "checks", actor="linkinil", street="turn"),
        event(27, "bets", actor="igOSUMaxme", amount=29_192, street="turn"),
        event(28, "folds", actor="linkinil", street="turn"),
        event(
            29,
            "uncalled_bet_returned",
            actor="igOSUMaxme",
            amount=29_192,
            street="turn",
        ),
        event(
            30,
            "collected_main_pot",
            actor="igOSUMaxme",
            amount=39_166,
            street="showdown",
        ),
    ]

    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("real-h2", {actor: 100_000 for actor in players}, rows),
        completed=False,
    )

    accounting = report["accounting"]
    assert report["math_status"] == MathStatus.MATH_CLOSED.value
    assert accounting["gross_contributions"] == 68_358
    assert accounting["total_returns"] == 29_192
    assert accounting["net_pot"] == 39_166
    assert accounting["payout_total"] == 39_166
    assert accounting["outstanding_pot"] == 0
    assert accounting["payout_matches_net_pot"] is True
    assert report["chip_conservation"]["matches"] is True


def _real_h3_rows() -> list[dict]:
    players = [
        "damir6635",
        "veteran51",
        "igOSUMaxme",
        "ibra05ru",
        "linkinil",
        "bsstxt",
        "zwing79",
        "easybro",
    ]
    rows = [
        *[
            event(index, "posts_ante", actor=actor, amount=300)
            for index, actor in enumerate(players, 1)
        ],
        event(9, "posts_small_blind", actor="linkinil", amount=1_250),
        event(10, "posts_big_blind", actor="bsstxt", amount=2_500),
        event(11, "folds", actor="zwing79"),
        event(12, "folds", actor="veteran51"),
        event(13, "folds", actor="igOSUMaxme"),
        event(14, "folds", actor="ibra05ru"),
        event(15, "raises_to", actor="easybro", amount=7_500),
        event(16, "raises_to", actor="damir6635", amount=28_650),
        event(
            17,
            "raises_to",
            actor="linkinil",
            amount=79_592,
            frame=2280,
            raw="linkinil nosbiwaert ao 79 592 u uaerT | Ba-6aHK",
        ),
        event(18, "folds", actor="bsstxt"),
        event(19, "calls", actor="easybro", amount=72_092),
        event(
            20,
            "calls",
            actor="damir6635",
            amount=33_023,
            raw="damir6635 ypasunbaet 33 023 u uaerT | Ba-6aHK",
        ),
        event(21, "collected_main_pot", actor="easybro", amount=189_919),
        event(22, "collected_side_pot", actor="easybro", amount=35_838),
    ]
    rows[16]["status_flag"] = "all_in"
    rows[19]["status_flag"] = "all_in"
    return rows


def test_real_h3_full_contribution_chain_closes_exact_main_and_side_pots() -> None:
    stacks = {
        "zwing79": 116_564,
        "easybro": 125_200,
        "damir6635": 61_973,
        "veteran51": 123_303,
        "igOSUMaxme": 68_358,
        "ibra05ru": 289_987,
        "linkinil": 79_892,
        "bsstxt": 72_834,
    }
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("real-h3", stacks, _real_h3_rows(), closed=True),
        completed=True,
    )

    accounting = report["accounting"]
    assert report["math_status"] == MathStatus.MATH_CLOSED.value
    assert accounting["gross_contributions"] == 225_757
    assert accounting["total_returns"] == 0
    assert accounting["net_pot"] == 225_757
    assert accounting["payout_total"] == 225_757
    assert accounting["outstanding_pot"] == 0
    assert accounting["pots"] == [
        {
            **accounting["pots"][0],
            "pot_id": "main",
            "cap": 61_973,
            "amount": 189_919,
            "eligible_players": ["damir6635", "easybro", "linkinil"],
        },
        {
            **accounting["pots"][1],
            "pot_id": "side_1",
            "cap": 79_892,
            "amount": 35_838,
            "eligible_players": ["easybro", "linkinil"],
        },
    ]
    assert report["players"]["easybro"]["predicted_ending_stack"] == 271_065
    assert report["players"]["damir6635"]["predicted_ending_stack"] == 0
    assert report["players"]["linkinil"]["predicted_ending_stack"] == 0
    assert report["chip_conservation"]["matches"] is True
    assert report["carry_forward"]["safe"] is True
    assert report["diagnostics"] == []


def test_h3_side_pot_rejects_ineligible_recipient() -> None:
    stacks = {
        "zwing79": 116_564,
        "easybro": 125_200,
        "damir6635": 61_973,
        "veteran51": 123_303,
        "igOSUMaxme": 68_358,
        "ibra05ru": 289_987,
        "linkinil": 79_892,
        "bsstxt": 72_834,
    }
    rows = _real_h3_rows()
    rows[-1]["actor"] = "damir6635"
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("real-h3-bad-side", stacks, rows, closed=True), completed=True
    )

    assert report["math_status"] == MathStatus.MATH_CONTRADICTED.value
    assert "ineligible_pot_recipient" in {
        diagnostic["code"] for diagnostic in report["diagnostics"]
    }


def test_real_h2_trusted_endings_are_exact_h3_starting_carry() -> None:
    h2_stacks = {
        "zwing79": 116_864,
        "easybro": 125_500,
        "damir6635": 67_273,
        "veteran51": 123_603,
        "igOSUMaxme": 44_750,
        "ibra05ru": 291_537,
        "linkinil": 95_450,
        "bsstxt": 73_134,
    }
    players = list(h2_stacks)
    rows = [
        *[
            event(index, "posts_ante", actor=actor, amount=300)
            for index, actor in enumerate(players, 1)
        ],
        event(9, "posts_small_blind", actor="ibra05ru", amount=1_250),
        event(10, "posts_big_blind", actor="linkinil", amount=2_500),
        event(11, "folds", actor="bsstxt"),
        event(12, "folds", actor="zwing79"),
        event(13, "folds", actor="easybro"),
        event(14, "raises_to", actor="damir6635", amount=5_000),
        event(15, "folds", actor="veteran51"),
        event(16, "calls", actor="igOSUMaxme", amount=5_000),
        event(17, "folds", actor="ibra05ru"),
        event(18, "calls", actor="linkinil", amount=2_500),
        event(19, "street_flop", street="flop"),
        event(20, "checks", actor="linkinil", street="flop"),
        event(21, "checks", actor="damir6635", street="flop"),
        event(22, "bets", actor="igOSUMaxme", amount=10_258, street="flop"),
        event(23, "calls", actor="linkinil", amount=10_258, street="flop"),
        event(24, "folds", actor="damir6635", street="flop"),
        event(25, "street_turn", street="turn"),
        event(26, "checks", actor="linkinil", street="turn"),
        event(27, "bets", actor="igOSUMaxme", amount=29_192, street="turn"),
        event(28, "folds", actor="linkinil", street="turn"),
        event(29, "uncalled_bet_returned", actor="igOSUMaxme", amount=29_192, street="turn"),
        event(30, "collected_main_pot", actor="igOSUMaxme", amount=39_166),
    ]
    expected_h3 = {
        "zwing79": 116_564,
        "easybro": 125_200,
        "damir6635": 61_973,
        "veteran51": 123_303,
        "igOSUMaxme": 68_358,
        "ibra05ru": 289_987,
        "linkinil": 79_892,
        "bsstxt": 72_834,
    }
    engine = ContinuousChipAccountingEngine()
    h2_report = engine.analyze_hand(
        hand("real-h2-carry", h2_stacks, rows, closed=True), completed=True
    )
    h3_report = engine.analyze_hand(
        hand("real-h3-carry", expected_h3, _real_h3_rows(), closed=True),
        completed=True,
    )

    assert h2_report["math_status"] == MathStatus.MATH_CLOSED.value
    assert {
        actor: row["predicted_next_starting_stack"]
        for actor, row in (
            (entry["actor"], entry)
            for entry in h2_report["carry_forward"]["players"]
        )
    } == expected_h3
    assert {
        row["actor"]: row["source"]
        for row in h3_report["starting_stack_decisions"]
    } == {actor: "math_carry_forward" for actor in expected_h3}
    assert h3_report["math_status"] == MathStatus.MATH_CLOSED.value


def test_golden_527595_accounting_fixture() -> None:
    players = [f"P{i}" for i in range(1, 9)]
    stacks = {actor: 1_000_000 for actor in players}
    stacks["P5"] = 243_650
    stacks["P6"] = 249_700
    rows = [event(i, "posts_ante", actor=actor, amount=300) for i, actor in enumerate(players, 1)]
    rows += [
        event(9, "posts_small_blind", actor="P1", amount=1_250),
        event(10, "posts_big_blind", actor="P2", amount=2_500),
        event(11, "raises_to", actor="P3", amount=5_250),
        event(12, "raises_to", actor="P4", amount=29_495),
        event(13, "raises_to_all_in", actor="P5", amount=243_350),
        event(14, "raises_to_all_in", actor="P6", amount=249_400),
        event(15, "folds", actor="P7"),
        event(16, "folds", actor="P8"),
        event(17, "folds", actor="P1"),
        event(18, "folds", actor="P2"),
        event(19, "folds", actor="P3"),
        event(20, "folds", actor="P4"),
        event(21, "uncalled_bet_returned", actor="P6", amount=6_050),
        event(22, "collected_main_pot", actor="P5", amount=527_595),
    ]
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("golden-527595", stacks, rows), completed=False
    )
    assert report["accounting"] == {
        **report["accounting"],
        "gross_contributions": 533_645,
        "total_returns": 6_050,
        "net_pot": 527_595,
        "payout_total": 527_595,
        "outstanding_pot": 0,
        "payout_matches_net_pot": True,
    }
    assert report["players"]["P6"]["effective_betting_contribution"] == 243_350
    assert report["players"]["P6"]["effective_contribution"] == 243_650
    assert report["chip_conservation"]["matches"] is True


def test_split_pot_payouts_sum_to_18400() -> None:
    rows = [
        event(1, "raises_to_all_in", actor="A", amount=9_200),
        event(2, "calls_all_in", actor="B", amount=9_200),
        event(3, "collected_main_pot", actor="A", amount=9_200),
        event(4, "collected_main_pot", actor="B", amount=9_200),
    ]
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("split", {"A": 9_200, "B": 9_200}, rows), completed=False
    )
    assert report["accounting"]["payout_total"] == 18_400
    assert len(report["accounting"]["payouts"]["main"]) == 2


def test_side_pot_foundation_builds_unbounded_eligibility_layers() -> None:
    rows = [
        event(1, "bets", actor="A", amount=100),
        event(2, "raises_to", actor="B", amount=200),
        event(3, "raises_to", actor="C", amount=300),
        event(4, "calls", actor="D", amount=300),
        event(5, "raises_to", actor="B", amount=400),
        event(6, "folds", actor="D"),
        event(7, "calls", actor="C", amount=100),
    ]
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("side", {"A": 100, "B": 500, "C": 500, "D": 500}, rows), completed=False
    )
    pots = report["accounting"]["pots"]
    assert [pot["pot_id"] for pot in pots] == ["main", "side_1"]
    assert [pot["amount"] for pot in pots] == [400, 800]
    assert pots[0]["eligible_players"] == ["A", "B", "C"]
    assert pots[1]["eligible_players"] == ["B", "C"]
    assert pots[0]["eligible_players"] == ["A", "B", "C"]
    assert pots[-1]["eligible_players"] == ["B", "C"]


def test_rebuy_is_legal_external_supply_injection() -> None:
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("rebuy", {"A": 1_000, "B": 1_000}, [event(1, "rebuy", actor="A", amount=5_000)]),
        completed=False,
    )
    assert report["players"]["A"]["current_stack"] == 6_000
    assert report["chip_conservation"]["external_injections"] == 5_000
    assert report["chip_conservation"]["matches"] is True


def test_player_leave_removes_remaining_stack_from_tracked_supply() -> None:
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("leave", {"A": 1_000, "B": 2_000}, [event(1, "player_left", actor="A")]),
        completed=False,
    )
    assert report["players"]["A"]["active"] is False
    assert report["chip_conservation"]["tracked_supply_removed"] == 1_000
    assert report["chip_conservation"]["matches"] is True


def test_player_join_needs_fresh_seed_and_changes_supply_legally() -> None:
    base = hand("join", {"A": 1_000, "B": 1_000}, [event(1, "player_joined", actor="C", amount=3_000)])
    base["seat_map"] = {1: "A", 2: "B"}
    report = ContinuousChipAccountingEngine().analyze_hand(base, completed=False)
    assert report["players"]["C"]["starting_stack_source"] == "join_event_fresh_seed"
    assert report["players"]["C"]["current_stack"] == 3_000
    assert report["chip_conservation"]["matches"] is True


def test_verified_ending_stack_carries_to_same_occupant_next_hand() -> None:
    engine = ContinuousChipAccountingEngine()
    first = engine.analyze_hand(hand("h1", {"A": 1_000, "B": 1_000}, []), completed=False)
    second = engine.analyze_hand(hand("h2", {"A": 1_000, "B": 1_000}, []), completed=False)
    assert first["carry_forward"]["safe"] is True
    assert second["starting_stack_decisions"][0]["source"] == "math_carry_forward"
    assert second["stack_observations"][0]["status"] == ValidationStatus.SUPPORTED.value


def test_carry_mismatch_is_reported_without_overwriting_or_crashing() -> None:
    engine = ContinuousChipAccountingEngine()
    engine.analyze_hand(
        hand("h1", {"A": 1_000, "B": 1_000}, [], seats={1: "A", 2: "B"}),
        completed=False,
    )

    second = engine.analyze_hand(
        hand("h2", {"A": 1_100, "B": 1_000}, [], seats={1: "A", 2: "B"}),
        completed=False,
    )

    observation = next(
        row for row in second["stack_observations"] if row["actor"] == "A"
    )
    diagnostic = next(
        row
        for row in second["diagnostics"]
        if row["code"] == "stack_observation_mismatch"
    )
    assert observation["status"] == ValidationStatus.CONTRADICTED.value
    assert observation["difference"] == 100
    assert observation["math_state_overwritten"] is False
    assert diagnostic["status"] == ValidationStatus.CONTRADICTED.value
    assert diagnostic["context"]["observation_status"] == (
        ValidationStatus.CONTRADICTED.value
    )


def test_changed_occupant_blocks_carry_and_requires_observed_seed() -> None:
    engine = ContinuousChipAccountingEngine()
    engine.analyze_hand(hand("h1", {"A": 1_000, "B": 1_000}, [], seats={1: "A", 2: "B"}), completed=False)
    second = engine.analyze_hand(
        hand("h2", {"C": 2_000, "B": 1_000}, [], seats={1: "C", 2: "B"}),
        completed=False,
    )
    c = next(row for row in second["starting_stack_decisions"] if row["actor"] == "C")
    assert c["decision"] == "blocked_changed_occupant"
    assert c["selected_starting_stack"] == 2_000


def test_unresolved_hand_blocks_trusted_carry_forward() -> None:
    engine = ContinuousChipAccountingEngine()
    first = engine.analyze_hand(
        hand(
            "h1",
            {"A": 1_000, "B": 1_000},
            [event(1, "posts_big_blind", actor="B", amount=100), event(2, "calls", actor="A", amount=None)],
        ),
        completed=False,
    )
    assert first["math_status"] == MathStatus.MATH_UNRESOLVED.value
    second = engine.analyze_hand(hand("h2", {"A": 900, "B": 900}, []), completed=False)
    a = next(row for row in second["starting_stack_decisions"] if row["actor"] == "A")
    assert a["decision"] == "blocked_untrusted_previous_hand"
    assert a["source"] == "production_observation"


def test_matching_stack_observation_is_supported() -> None:
    row = ContinuousChipAccountingEngine.compare_stack_observation(
        actor="A", predicted=184_350, observed=184_350, phase="hand_start"
    )
    assert row["status"] == ValidationStatus.SUPPORTED.value
    assert row["difference"] == 0


def test_mismatching_stack_observation_is_diagnostic_and_does_not_overwrite() -> None:
    row = ContinuousChipAccountingEngine.compare_stack_observation(
        actor="A", predicted=184_350, observed=184_850, phase="hand_start"
    )
    assert row["status"] == ValidationStatus.CONTRADICTED.value
    assert row["difference"] == 500
    assert row["math_state_overwritten"] is False


def test_unknown_raise_is_inferred_from_stack_delta() -> None:
    result = AmountInferenceEngine().infer(
        semantic_type=SemanticType.RAISE_TO,
        stack_before=150_000,
        stack_after=112_500,
        existing_street_contribution=2_500,
    )
    assert result["selected_candidate"] == 40_000
    assert result["status"] == ValidationStatus.WEAK.value


def test_unknown_call_is_inferred_from_current_target() -> None:
    result = AmountInferenceEngine().infer(
        semantic_type=SemanticType.CALL,
        current_target=40_000,
        existing_street_contribution=2_500,
    )
    assert result["selected_candidate"] == 37_500


def test_amount_is_supported_by_later_return_and_other_evidence() -> None:
    result = AmountInferenceEngine().infer(
        semantic_type=SemanticType.BET,
        raw_ocr_amount=56_000,
        stack_before=100_000,
        stack_after=44_000,
        later_uncalled_return=56_000,
    )
    assert result["status"] == ValidationStatus.SUPPORTED.value
    assert result["selected_candidate"] == 56_000
    assert result["candidates"][0]["independent_support"] == 3


def test_two_math_sources_strongly_contradict_raw_ocr_amount() -> None:
    result = AmountInferenceEngine().infer(
        semantic_type=SemanticType.BET,
        raw_ocr_amount=30_000,
        stack_before=100_000,
        stack_after=62_000,
        next_call_equation=38_000,
    )
    assert result["selected_candidate"] == 38_000
    assert result["status"] == ValidationStatus.CONTRADICTED.value
    assert result["raw_ocr_contradicted"] is True


def test_three_different_amount_sources_remain_unresolved() -> None:
    result = AmountInferenceEngine().infer(
        semantic_type=SemanticType.BET,
        raw_ocr_amount=30_000,
        stack_before=100_000,
        stack_after=62_000,
        next_call_equation=40_000,
    )
    assert result["selected_candidate"] is None
    assert result["status"] == ValidationStatus.UNRESOLVED.value


def test_future_hand_observation_can_select_prior_hypothesis() -> None:
    engine = ContinuousChipAccountingEngine()
    engine.register_stack_hypotheses(
        hypothesis_id="event-x",
        source_hand_id="100",
        seat_id=1,
        occupant_id="stable-A",
        ending_stacks={"A": 146_300, "B": 151_300},
    )
    first = engine.observe_future_stack(
        hypothesis_id="event-x", hand_id="101", seat_id=1, occupant_id="stable-A", observed_stack=146_300
    )
    second = engine.observe_future_stack(
        hypothesis_id="event-x", hand_id="102", seat_id=1, occupant_id="stable-A", observed_stack=146_300
    )
    assert first["selected"] == "A"
    assert second["candidates"]["A"]["supporting_hands"] == ["101", "102"]


def test_scheduled_checkpoint_is_requested_at_25_completed_hands() -> None:
    policy = CheckpointPolicy(interval=25)
    for index in range(1, 25):
        assert policy.on_hand_completed(
            hand_id=str(index), predicted_stacks={1: 1_000}, occupant_map={1: "A"}
        ) is None
    request = policy.on_hand_completed(
        hand_id="25", predicted_stacks={1: 1_000}, occupant_map={1: "A"}
    )
    assert request is not None
    assert request.reasons == ("scheduled_interval_25",)


def test_conflict_triggered_checkpoint_is_immediate_and_deduplicated() -> None:
    policy = CheckpointPolicy(interval=25)
    first = policy.on_hand_completed(
        hand_id="1", predicted_stacks={1: 1_000}, occupant_map={1: "A"}, reasons=["chip_conservation_contradiction"]
    )
    duplicate = policy.on_hand_completed(
        hand_id="1", predicted_stacks={1: 1_000}, occupant_map={1: "A"}, reasons=["chip_conservation_contradiction"]
    )
    assert first is duplicate
    assert len(policy.requests) == 1


def test_checkpoint_request_respects_budget_without_calling_provider() -> None:
    policy = CheckpointPolicy(interval=1)
    request = policy.on_hand_completed(
        hand_id="1", predicted_stacks={1: 1_000}, occupant_map={1: "A"}, budget_available=False
    )
    assert request is not None
    assert request.status == "SUPPRESSED_BUDGET"
    assert request.payload["provider_invoked"] is False


def test_checkpoint_mismatch_does_not_overwrite_mathematical_state() -> None:
    policy = CheckpointPolicy(interval=1)
    request = policy.on_hand_completed(
        hand_id="25", predicted_stacks={1: 91_200}, occupant_map={1: "B"}
    )
    assert request is not None
    result = policy.record_result(
        request.request_id, observed_stacks={1: 98_700}, observed_occupants={1: "B"}
    )
    assert result["mismatches"][0]["checkpoint_mismatch"] == 7_500
    assert result["math_state_overwritten"] is False


def test_two_successful_checkpoints_mark_interval_verified() -> None:
    policy = CheckpointPolicy(interval=1)
    first = policy.on_hand_completed(
        hand_id="100", predicted_stacks={1: 10_000}, occupant_map={1: "A"}
    )
    assert first is not None
    policy.record_result(first.request_id, observed_stacks={1: 10_000}, observed_occupants={1: "A"})
    second = policy.on_hand_completed(
        hand_id="125", predicted_stacks={1: 12_000}, occupant_map={1: "A"}
    )
    assert second is not None
    result = policy.record_result(second.request_id, observed_stacks={1: 12_000}, observed_occupants={1: "A"})
    assert result["verified_interval"]["status"] == "CHECKPOINT_VERIFIED"
    assert result["verified_interval"]["from_hand_id"] == "100"
    assert result["verified_interval"]["to_hand_id"] == "125"


def test_h3_frame_2540_math_makes_raise_hypothesis_impossible() -> None:
    raw = "[23:07] @ linkinil noebwaer go 79 592 u ugér Ba-6aHK"
    rows = [
        event(1, "posts_small_blind", actor="linkinil", amount=1_250),
        event(2, "posts_big_blind", actor="B", amount=2_500),
        event(3, "folds", actor="linkinil"),
        event(4, "street_flop", street="flop"),
        event(84, "raises_to", actor="linkinil", amount=79_592, street="flop", frame=2540, raw=raw),
    ]
    report = ContinuousChipAccountingEngine().analyze_hand(
        hand("h3", {"linkinil": 65_284, "B": 100_000}, rows), completed=False
    )
    target = report["events"][-1]
    assert target["source_frame_index"] == 2540
    assert target["hypothetical"] == {
        **target["hypothetical"],
        "raise_to": 79_592,
        "additional_chips": 79_592,
        "stack_before": 64_034,
        "stack_after_if_applied": -15_558,
        "pot_increase_if_applied": 79_592,
        "mathematically_possible": False,
        "blocked_by_folded_state": True,
        "insufficient_stack": True,
    }
    assert report["players"]["linkinil"]["current_stack"] == 64_034
    assert report["math_status"] == MathStatus.MATH_CONTRADICTED.value


def test_shadow_math_never_mutates_canonical_production_hand() -> None:
    source = hand(
        "immutable",
        {"A": 1_000, "B": 1_000},
        [event(1, "posts_small_blind", actor="A", amount=50), event(2, "posts_big_blind", actor="B", amount=100)],
    )
    before = deepcopy(source)
    report = ContinuousChipAccountingEngine().analyze_hand(source, completed=False)
    assert source == before
    assert report["raw_canonical_production_unchanged"] is True
    assert report["production_mutation"] is False
    assert report["gpt_api_calls"] == 0


def test_open_round_pot_mismatch_is_weak_not_confirmed_math_contradiction() -> None:
    source = hand(
        "open-pot",
        {"A": 1_000, "B": 1_000},
        [
            event(1, "posts_small_blind", actor="A", amount=50),
            event(2, "posts_big_blind", actor="B", amount=100),
        ],
    )
    source["pot_observations"] = [{
        "street": "preflop",
        "source_frame_index": 60,
        "pot_top_observed_chips": 900,
        "pot_top_confidence": .95,
        "pot_center_observed_chips": 900,
        "pot_center_confidence": .95,
        "betting_round_closed": False,
    }]

    report = ContinuousChipAccountingEngine().analyze_hand(source, completed=False)

    assert report["pot_reconciliations"][0]["pot_reconciliation_status"] == "CONTRADICTED"
    assert report["math_status"] == MathStatus.MATH_WEAK.value
    assert any(
        row["code"] == "OPEN_ROUND_POT_COMPARISON_DEFERRED"
        and row["status"] == ValidationStatus.WEAK.value
        for row in report["diagnostics"]
    )
    assert not any(
        row["status"] == ValidationStatus.CONTRADICTED.value
        for row in report["diagnostics"]
    )


def test_closed_pot_below_retained_ledger_keeps_missing_return_unresolved() -> None:
    source = hand(
        "closed-pot-missing-return",
        {"A": 1_000, "B": 1_000},
        [
            event(1, "posts_small_blind", actor="A", amount=50),
            event(2, "posts_big_blind", actor="B", amount=100),
            event(3, "street_flop", street="flop", frame=60),
        ],
    )
    source["pot_observations"] = [{
        "street": "preflop",
        "source_frame_index": 80,
        "pot_top_observed_chips": 100,
        "pot_top_confidence": .95,
        "pot_center_observed_chips": 100,
        "pot_center_confidence": .95,
        "betting_round_closed": True,
    }]

    report = ContinuousChipAccountingEngine().analyze_hand(source, completed=False)

    assert report["pot_reconciliations"][0]["pot_reconciliation_status"] == "CONTRADICTED"
    assert report["math_status"] == MathStatus.MATH_WEAK.value
    assert any(
        row["code"] == "POT_BELOW_LEDGER_MISSING_RETURN_UNRESOLVED"
        and row["status"] == ValidationStatus.WEAK.value
        for row in report["diagnostics"]
    )


def test_unattributed_ante_pool_is_included_in_main_pot_slice() -> None:
    source = hand(
        "central-ante-pool",
        {"A": 1_000, "B": 1_000},
        [
            event(1, "posts_small_blind", actor="A", amount=50),
            event(2, "posts_big_blind", actor="B", amount=100),
            event(3, "calls", actor="A", amount=50),
            event(4, "collected_main_pot", actor="B", amount=400),
        ],
        closed=True,
    )
    source["starting_stack_normalization"] = {"displayed_ante_pool": 200}

    report = ContinuousChipAccountingEngine().analyze_hand(source, completed=True)

    assert report["ante_pool"]["ante_unattributed_chips"] == 200
    assert report["accounting"]["net_pot"] == 400
    assert report["accounting"]["pots"][0]["amount"] == 400
    assert report["math_status"] == MathStatus.MATH_CLOSED.value


def test_first_hand_math_rejects_nonterminal_snapshot_initialization() -> None:
    source = hand(
        "h1-pending",
        {"A": 1_000, "B": 1_000},
        [event(1, "posts_small_blind", actor="A", amount=50)],
    )
    source["first_hand_initialization"] = {
        "snapshot_status": "request_started",
        "terminal_before_assembly": False,
        "timeline": [],
    }

    with pytest.raises(RuntimeError, match="cannot initialize"):
        ContinuousChipAccountingEngine().analyze_hand(source, completed=False)


def test_first_hand_trace_orders_math_initialization_before_exactly_one_first_event() -> None:
    source = hand(
        "h1-ordered",
        {"A": 1_000, "B": 1_000},
        [
            event(1, "posts_small_blind", actor="A", amount=50, frame=120),
            event(2, "posts_big_blind", actor="B", amount=100, frame=120),
        ],
    )
    source["first_hand_initialization"] = {
        "snapshot_status": "success",
        "terminal_before_assembly": True,
        "timeline": [
            {"sequence": 4, "event": "START_SNAPSHOT_ACCEPTED"},
            {"sequence": 5, "event": "START_ROSTER_ESTABLISHED"},
            {"sequence": 6, "event": "START_STACKS_ESTABLISHED"},
        ],
    }

    report = ContinuousChipAccountingEngine().analyze_hand(source, completed=False)
    timeline = report["first_hand_initialization"]["timeline"]

    assert [row["event"] for row in timeline[-2:]] == [
        "MATH_STATE_INITIALIZED", "FIRST_MATH_EVENT_APPLIED"
    ]
    assert timeline[-1]["source_frame_index"] == 120
    assert timeline[-1]["applied_delta"] == -50
    assert sum(row["event"] == "FIRST_MATH_EVENT_APPLIED" for row in timeline) == 1
    assert len(report["events"]) == 2

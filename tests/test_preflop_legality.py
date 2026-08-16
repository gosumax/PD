from __future__ import annotations

import pytest

from app.poker.preflop_legality import PreflopActionLegalityValidator


def action(
    index: int,
    seat: int,
    event_type: str,
    amount: int | None = None,
    *,
    inferred: bool = False,
    line_hash: str | None = None,
    merge_pos: int | None = None,
) -> dict:
    return {
        "event_type": event_type,
        "street": "preflop",
        "actor": chr(64 + seat),
        "actor_seat": seat,
        "actor_resolved": True,
        "amount": amount,
        "inferred": inferred,
        "inferred_reason": "order_gap" if inferred else None,
        "source": {
            "event_index": index,
            "source_frame_index": index * 20,
            "merge_frame_pos": index if merge_pos is None else merge_pos,
            "line_hash": line_hash or f"line-{index}",
            "timestamp": f"00:{index:02d}",
        },
    }


def blind(index: int, seat: int, event_type: str, amount: int) -> dict:
    return action(index, seat, event_type, amount)


def validate(events: list[dict], forced: list[dict] | None = None):
    return PreflopActionLegalityValidator().validate(events, forced_bets=forced or [])


def types(rows: list[dict]) -> list[tuple[int, str]]:
    return [(int(row["actor_seat"]), str(row["event_type"])) for row in rows]


def reasons(report: dict) -> list[str]:
    return [str(row["reason"]) for row in report["diagnostics"]]


def test_inferred_fold_is_retracted_by_confirmed_call() -> None:
    rows, report = validate(
        [action(1, 1, "folds", inferred=True), action(2, 1, "calls", 100)],
        [blind(0, 2, "posts_big_blind", 100)],
    )
    assert types(rows) == [(1, "calls")]
    assert "RETRACT_INFERRED_FOLD_CONFIRMED_LATER_ACTION" in reasons(report)


def test_inferred_fold_is_retracted_by_confirmed_raise() -> None:
    rows, report = validate(
        [action(1, 1, "folds", inferred=True), action(2, 1, "raises_to", 300)],
        [blind(0, 2, "posts_big_blind", 100)],
    )
    assert types(rows) == [(1, "raises_to")]
    assert report["counters"]["retracted"] == 1


def test_confirmed_fold_rejects_inferred_call() -> None:
    rows, report = validate(
        [action(1, 1, "folds"), action(2, 1, "calls", 100, inferred=True)],
        [blind(0, 2, "posts_big_blind", 100)],
    )
    assert types(rows) == [(1, "folds")]
    assert "LEGALITY_REJECT_AFTER_FOLD" in reasons(report)


def test_confirmed_fold_then_confirmed_call_is_explicit_conflict() -> None:
    rows, report = validate(
        [action(1, 1, "folds"), action(2, 1, "calls", 100)],
        [blind(0, 2, "posts_big_blind", 100)],
    )
    assert types(rows) == [(1, "folds")]
    assert report["has_conflicts"] is True
    assert "CONFLICT_CONFIRMED_ACTIONS" in reasons(report)


@pytest.mark.parametrize("later", ["folds", "calls", "raises_to"])
def test_all_in_is_terminal_for_later_betting_actions(later: str) -> None:
    amount = 300 if later in {"calls", "raises_to"} else None
    rows, report = validate([
        action(1, 1, "is_all_in", 1000),
        action(2, 1, later, amount, inferred=True),
    ])
    assert types(rows) == [(1, "is_all_in")]
    assert "LEGALITY_REJECT_AFTER_ALL_IN" in reasons(report)


def test_raise_three_bet_call_is_legal() -> None:
    rows, report = validate(
        [action(1, 1, "raises_to", 300), action(2, 2, "raises_to", 900), action(3, 1, "calls", 600)],
        [blind(0, 2, "posts_big_blind", 100)],
    )
    assert types(rows) == [(1, "raises_to"), (2, "raises_to"), (1, "calls")]
    assert report["counters"]["rejected"] == 0


def test_raise_three_bet_fold_is_legal() -> None:
    rows, _ = validate(
        [action(1, 1, "raises_to", 300), action(2, 2, "raises_to", 900), action(3, 1, "folds")],
        [blind(0, 2, "posts_big_blind", 100)],
    )
    assert types(rows) == [(1, "raises_to"), (2, "raises_to"), (1, "folds")]


def test_four_bet_returned_actions_are_legal() -> None:
    rows, report = validate(
        [
            action(1, 1, "raises_to", 300), action(2, 2, "raises_to", 900),
            action(3, 3, "raises_to", 2000), action(4, 1, "folds"),
            action(5, 2, "calls", 1100),
        ],
        [blind(0, 2, "posts_big_blind", 100)],
    )
    assert len(rows) == 5
    assert report["counters"]["rejected"] == 0


@pytest.mark.parametrize(
    ("event_type", "amount"),
    [("folds", None), ("calls", 100), ("raises_to", 300)],
)
def test_same_visual_occurrence_is_suppressed(event_type: str, amount: int | None) -> None:
    forced = [blind(0, 2, "posts_big_blind", 100)] if event_type != "folds" else []
    first = action(1, 1, event_type, amount, line_hash="same", merge_pos=10)
    replay = action(2, 1, event_type, amount, line_hash="same", merge_pos=11)
    rows, report = validate([first, replay], forced)
    assert len(rows) == 1
    assert report["counters"]["duplicates_suppressed"] == 1


def test_second_fold_is_duplicate_even_when_replayed_ocr_hash_drifts() -> None:
    rows, report = validate([
        action(1, 1, "folds", line_hash="first", merge_pos=1),
        action(20, 1, "folds", line_hash="ocr-drift", merge_pos=20),
    ])
    assert types(rows) == [(1, "folds")]
    assert report["counters"]["duplicates_suppressed"] == 1


def test_replayed_big_blind_does_not_inflate_highest_commitment() -> None:
    forced = [
        blind(0, 2, "posts_big_blind", 100),
        blind(1, 2, "posts_big_blind", 100),
        blind(2, 2, "posts_big_blind", 100),
    ]
    rows, report = validate([action(3, 1, "raises_to", 300)], forced)
    assert types(rows) == [(1, "raises_to")]
    assert report["current_highest_commitment"] == 300


def test_distinct_raises_by_same_player_are_not_deduplicated() -> None:
    rows, _ = validate(
        [
            action(1, 1, "raises_to", 300, line_hash="raise-300"),
            action(2, 2, "raises_to", 900),
            action(3, 1, "raises_to", 2400, line_hash="raise-2400"),
        ],
        [blind(0, 2, "posts_big_blind", 100)],
    )
    assert types(rows) == [(1, "raises_to"), (2, "raises_to"), (1, "raises_to")]


def test_check_facing_bet_is_illegal() -> None:
    rows, report = validate(
        [action(1, 1, "checks")], [blind(0, 2, "posts_big_blind", 100)]
    )
    assert rows == []
    assert "ILLEGAL_CHECK_FACING_BET" in reasons(report)


def test_call_when_nothing_owed_is_illegal() -> None:
    rows, report = validate([action(1, 1, "calls", 100)])
    assert rows == []
    assert "ILLEGAL_CALL_WITH_NOTHING_TO_CALL" in reasons(report)


def test_short_call_requires_direct_all_in_evidence() -> None:
    regular = action(2, 1, "calls", 33_023)
    rejected, rejected_report = validate(
        [
            action(0, 1, "raises_to", 28_650),
            action(1, 2, "raises_to", 79_592),
            regular,
        ],
        [blind(0, 2, "posts_big_blind", 2_500)],
    )
    assert types(rejected) == [(1, "raises_to"), (2, "raises_to")]
    assert "ILLEGAL_SHORT_CALL_NOT_ALL_IN" in reasons(rejected_report)

    all_in_call = action(2, 1, "calls", 33_023)
    all_in_call["status_flag"] = "all_in"
    accepted, accepted_report = validate(
        [
            action(0, 1, "raises_to", 28_650),
            action(1, 2, "raises_to", 79_592),
            all_in_call,
        ],
        [blind(0, 2, "posts_big_blind", 2_500)],
    )
    assert types(accepted) == [
        (1, "raises_to"),
        (2, "raises_to"),
        (1, "calls"),
    ]
    assert accepted_report["final_player_states"]["seat:1"] == "ALL_IN"


def test_bb_check_after_sb_complete_is_legal() -> None:
    forced = [blind(0, 1, "posts_small_blind", 50), blind(0, 2, "posts_big_blind", 100)]
    rows, report = validate([action(1, 1, "calls", 50), action(2, 2, "checks")], forced)
    assert types(rows) == [(1, "calls"), (2, "checks")]
    assert report["counters"]["rejected"] == 0


def test_sb_complete_bb_raise_sb_call_is_legal() -> None:
    forced = [blind(0, 1, "posts_small_blind", 50), blind(0, 2, "posts_big_blind", 100)]
    rows, report = validate([
        action(1, 1, "calls", 50), action(2, 2, "raises_to", 300),
        action(3, 1, "calls", 200),
    ], forced)
    assert len(rows) == 3
    assert report["counters"]["rejected"] == 0


def test_state_is_scoped_to_each_validation_call() -> None:
    validator = PreflopActionLegalityValidator()
    first, _ = validator.validate([action(1, 1, "folds")])
    second, _ = validator.validate(
        [action(1, 1, "calls", 100)],
        forced_bets=[blind(0, 2, "posts_big_blind", 100)],
    )
    assert types(first) == [(1, "folds")]
    assert types(second) == [(1, "calls")]

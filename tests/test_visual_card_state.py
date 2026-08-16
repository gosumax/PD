from __future__ import annotations

import numpy as np

from app.vision.cards import CardMatch, VisualCardState


CARDS = {1: "As", 2: "Kd", 3: "7c", 4: "Jh", 5: "2d", 6: "Qc", 7: "Qd", 8: "9s"}


def crop(*values: int):
    image = np.zeros((10, 10 * len(values), 3), dtype=np.uint8)
    for idx, value in enumerate(values):
        image[:, idx * 10:(idx + 1) * 10] = value
    return image


def matcher(slot):
    value = int(slot[0, 0, 0])
    card = CARDS.get(value)
    return CardMatch(card, .95) if card else None


def state():
    return VisualCardState(matcher)


def occupied(*values: int):
    image = np.zeros((80, 50 * len(values), 3), dtype=np.uint8)
    image[:] = (35, 35, 95)
    for idx, value in enumerate(values):
        x1, x2 = idx * 50, (idx + 1) * 50
        cv = image[:, x1:x2]
        cv[2:78, 2:48] = (45 + value, 75, 125)
        cv[2:78, 2:5] = 255; cv[2:5, 2:48] = 255
        cv[15:65, 20:30] = 255
        cv[0, 0] = value
    return image


def empty(count: int = 1):
    return np.full((80, 50 * count, 3), (35, 35, 95), dtype=np.uint8)


def observe_twice(s, flop=None, turn=None, river=None):
    s.observe_board(flop, turn, river)
    s.observe_board(flop, turn, river)


def test_no_board_is_preflop():
    assert state().street == "preflop"


def test_three_valid_cards_confirm_flop_once():
    s = state(); observe_twice(s, occupied(1, 2, 3))
    assert s.street == "flop" and s.board == ["As", "Kd", "7c"]
    assert s.transition_count["flop"] == 1


def test_failed_frame_does_not_regress_confirmed_flop():
    s = state(); observe_twice(s, occupied(1, 2, 3)); s.observe_board(empty(3))
    assert s.street == "flop"


def test_turn_and_river_transition_exactly_once():
    s = state(); observe_twice(s, occupied(1, 2, 3)); observe_twice(s, occupied(1, 2, 3), occupied(4)); observe_twice(s, occupied(1, 2, 3), occupied(4), occupied(5))
    assert s.street == "river" and s.board == ["As", "Kd", "7c", "Jh", "2d"]
    assert s.transition_count == {"flop": 1, "turn": 1, "river": 1}


def test_failed_turn_frame_does_not_regress():
    s = state(); observe_twice(s, occupied(1, 2, 3)); observe_twice(s, occupied(1, 2, 3), occupied(4)); s.observe_board(empty(3), empty())
    assert s.street == "turn"


def test_board_clear_does_not_reset_or_create_transition():
    s = state(); observe_twice(s, occupied(1, 2, 3)); s.observe_board(empty(3), empty(), empty())
    assert s.street == "flop" and s.transition_count["flop"] == 1


def test_explicit_new_hand_reset_clears_board():
    s = state(); observe_twice(s, occupied(1, 2, 3)); s.reset()
    assert s.street == "preflop" and s.board == []


def test_invisible_and_partial_shown_cards_are_not_fabricated():
    s = state()
    assert not s.observe_shown(2, crop(0, 0))
    assert not s.observe_shown(2, crop(6, 0))
    assert 2 not in s.shown


def test_two_shown_cards_attach_to_correct_seat_and_suppress_duplicates():
    s = state()
    assert s.observe_shown(2, crop(6, 7))
    assert not s.observe_shown(2, crop(6, 7))
    assert [m.card for m in s.shown[2]] == ["Qc", "Qd"]
    assert 5 not in s.shown


def test_seats_and_table_instances_are_isolated():
    table_a, table_b = state(), state()
    table_a.observe_shown(2, crop(6, 7)); table_b.observe_shown(5, crop(8, 1))
    assert set(table_a.shown) == {2}
    assert set(table_b.shown) == {5}


def test_duplicate_card_cannot_appear_twice_in_board_or_hole_pair():
    s = state(); observe_twice(s, occupied(1, 1, 3)); s.observe_shown(2, crop(6, 6))
    assert s.street == "flop" and s.board == [] and not s.shown


def test_random_small_noise_does_not_confirm_flop():
    s = state(); noisy = empty(3); noisy[10, 10] = 255
    observe_twice(s, noisy)
    assert s.street == "preflop"


def test_one_or_two_occupied_flop_slots_do_not_confirm_flop():
    one = np.concatenate([occupied(1), empty(2)], axis=1)
    two = np.concatenate([occupied(1, 2), empty(1)], axis=1)
    s = state(); observe_twice(s, one); observe_twice(s, two)
    assert s.street == "preflop"


def test_exact_matcher_failure_does_not_gate_flop():
    s = VisualCardState(lambda _slot: None)
    observe_twice(s, occupied(1, 2, 3))
    assert s.street == "flop" and s.flop_present and s.board == []


def test_turn_and_river_cannot_jump_prerequisite_streets():
    s = state(); observe_twice(s, empty(3), occupied(4), occupied(5))
    assert s.street == "preflop"
    observe_twice(s, occupied(1, 2, 3), empty(), occupied(5))
    assert s.street == "flop"


def test_unchanged_presence_uses_cache_and_no_duplicate_transition():
    s = state(); board = occupied(1, 2, 3); observe_twice(s, board); s.observe_board(board)
    assert s.transition_count["flop"] == 1
    assert s.presence_stats["cache_hits"] > 0

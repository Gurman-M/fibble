import numpy as np
import pytest

from fibble.env import play_game
from fibble.patterns import HAMMING, NUM_PATTERNS, decode
from fibble.strategies import make_strategy
from fibble.traces import DIFF_TILE, beliefs_after, caught_rows, format_annotated


def test_diff_tile_table():
    for t in range(0, NUM_PATTERNS, 7):
        for o in range(NUM_PATTERNS):
            differ = [i for i, (a, b) in enumerate(zip(decode(t), decode(o))) if a != b]
            expected = differ[0] if len(differ) == 1 else -1
            assert DIFF_TILE[t, o] == expected
    assert ((DIFF_TILE >= 0) == (HAMMING == 1)).all()


def _games(full_matrix, words, mode, n=12):
    strat = make_strategy("s2", full_matrix)
    return [
        play_game(strat, full_matrix, a, mode, seed=0)
        for a in range(0, words.num_answers, 2315 // n)
    ]


def _agree(matrix, after, turn, j):
    """Do all candidates after turn j agree on which tile lied on ``turn``?"""
    b = after[j]
    if b is None:  # the win
        return True
    tiles = DIFF_TILE[matrix[turn.guess, b.candidates], turn.shown_row]
    return bool((tiles == tiles[0]).all())


@pytest.mark.parametrize("mode", ["random", "adversarial"])
def test_caught_row_is_the_first_row_where_survivors_agree(full_matrix, words, mode):
    for rec in _games(full_matrix, words, mode):
        after = beliefs_after(rec, full_matrix)
        caught = caught_rows(rec, full_matrix)
        for r, (turn, c) in enumerate(zip(rec.turns, caught, strict=True)):
            if turn.guess == rec.answer:
                assert c is None  # the win has no lie
                continue
            assert turn.lie_tile is not None

            if c is None:  # never caught: the game was lost
                assert not rec.won
                assert not any(
                    _agree(full_matrix, after, turn, j) for j in range(r, len(rec.turns))
                )
                continue
            assert c >= r and _agree(full_matrix, after, turn, c)
            assert not any(_agree(full_matrix, after, turn, j) for j in range(r, c))
            # The answer is always a survivor, so the agreed tile is the real lie tile.
            b = after[c]
            if b is not None:
                assert (
                    DIFF_TILE[full_matrix[turn.guess, b.candidates[0]], turn.shown_row]
                    == turn.lie_tile
                )


def test_one_candidate_left_catches_every_lie(full_matrix, words):
    for rec in _games(full_matrix, words, "random"):
        after = beliefs_after(rec, full_matrix)
        caught = caught_rows(rec, full_matrix)
        for j, b in enumerate(after):
            if b is not None and len(b) == 1:
                assert all(c is not None and c <= j for c in caught[: j + 1])


def test_beliefs_after_match_the_record(full_matrix, words):
    for rec in _games(full_matrix, words, "random"):
        for turn, b in zip(rec.turns, beliefs_after(rec, full_matrix), strict=True):
            if b is not None:
                assert len(b) == turn.b_after


def test_wordle_has_no_lies_to_catch(full_matrix, words):
    rec = _games(full_matrix, words, "wordle", n=1)[0]
    assert caught_rows(rec, full_matrix) == [None] * len(rec.turns)
    text = format_annotated(rec, words, full_matrix)
    assert "lie caught" not in text


def test_format_annotated(full_matrix, words):
    strat = make_strategy("s2", full_matrix)
    rec = play_game(strat, full_matrix, words.index_of("crane"), "random", seed=0)
    text = format_annotated(rec, words, full_matrix)
    lines = text.splitlines()
    assert lines[0].startswith("s2 | random | answer CRANE | seed 0 | won in")
    assert "lie caught" in lines[1]
    assert len(lines) == 2 + rec.num_guesses
    assert lines[-1].endswith("solved")
    assert all(line == line.rstrip() for line in lines)
    assert np.all([("tile " in line) for line in lines[2:-1]])

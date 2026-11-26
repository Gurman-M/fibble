import numpy as np
import pytest

from fibble.belief import Belief
from fibble.patterns import ALL_GREEN, GREEN, GREY, HAMMING, YELLOW, decode, encode, lies


def test_initial_belief_has_every_answer(full_matrix, words):
    b = Belief.initial(full_matrix, lying=True)
    assert len(b) == words.num_answers
    assert 0 in b and words.num_answers - 1 in b
    assert words.num_answers not in b


def test_wordle_filter_is_exact_match(full_matrix, words):
    b = Belief.initial(full_matrix, lying=False)
    g, a = words.index_of("salet"), words.index_of("crane")
    row = int(full_matrix[g, a])
    after = b.after(g, row)
    assert a in after
    assert np.array_equal(after.candidates, np.nonzero(full_matrix[g] == row)[0])


def test_fibble_removes_exact_match(full_matrix, words):
    # A truthful row can't happen in Fibble, so the answer that matches it exactly goes.
    b = Belief.initial(full_matrix, lying=True)
    g, a = words.index_of("salet"), words.index_of("crane")
    after = b.after(g, int(full_matrix[g, a]))
    assert a not in after


@pytest.mark.parametrize("guess_word", ["salet", "crane", "fuzzy", "eerie"])
def test_fibble_keeps_exactly_the_one_lie_answers(full_matrix, words, guess_word):
    # Checks both directions: nothing inconsistent is kept, and nothing consistent
    # is dropped. The reference uses lies() instead of HAMMING, so it's a separate
    # code path from the filter.
    g = words.index_of(guess_word)
    lie_rows = [{lie.row for lie in lies(t)} for t in range(243)]
    true_rows = full_matrix[g].tolist()
    rng = np.random.default_rng(1)
    # Rows a liar could really show for this guess, so the expected sets aren't empty.
    for a0 in rng.choice(words.num_answers, size=15, replace=False).tolist():
        options = lies(true_rows[a0])
        row = options[int(rng.integers(len(options)))].row
        after = Belief.initial(full_matrix, lying=True).after(g, row)
        expected = [a for a, t in enumerate(true_rows) if a != g and row in lie_rows[t]]
        assert after.candidates.tolist() == expected
        assert a0 in after or a0 == g


def test_true_answer_survives_every_lie(full_matrix, words):
    rng = np.random.default_rng(0)
    b = Belief.initial(full_matrix, lying=True)
    for _ in range(300):
        g = int(rng.integers(words.num_guesses))
        a = int(rng.integers(words.num_answers))
        if g == a:
            continue
        for lie in lies(int(full_matrix[g, a])):
            assert a in b.after(g, lie.row)


def test_wrong_guess_removed_in_four_green_case(full_matrix, one_letter_apart):
    # True row is four greens and a grey. The liar turns the grey yellow, so the
    # shown row is one tile from all-green and the guess would pass the filter.
    g, a = one_letter_apart
    true = decode(int(full_matrix[g, a]))
    assert sorted(true) == [GREY, GREEN, GREEN, GREEN, GREEN]
    shown = list(true)
    shown[true.index(GREY)] = YELLOW
    shown_row = encode(shown)
    assert HAMMING[shown_row, ALL_GREEN] == 1  # the trap

    after = Belief.initial(full_matrix, lying=True).after(g, shown_row)
    assert g not in after
    assert a in after


def test_after_returns_new_belief(full_matrix):
    b = Belief.initial(full_matrix, lying=True)
    before = b.candidates.copy()
    b.after(0, 0)
    assert np.array_equal(b.candidates, before)


@pytest.mark.parametrize("lying", [True, False])
def test_candidates_stay_sorted(full_matrix, lying):
    b = Belief.initial(full_matrix, lying=lying).after(100, 0).after(5000, 81)
    assert (np.diff(b.candidates) > 0).all()


def test_candidates_are_read_only(full_matrix):
    for b in (Belief.initial(full_matrix, True), Belief.initial(full_matrix, True).after(100, 0)):
        with pytest.raises(ValueError):
            b.candidates[0] = 99


@pytest.mark.parametrize("bad", [[3, 1, 2], [1, 1, 2], [[0, 1]]])
def test_rejects_unsorted_or_malformed_candidates(full_matrix, bad):
    with pytest.raises(ValueError):
        Belief(full_matrix, np.array(bad), lying=True)

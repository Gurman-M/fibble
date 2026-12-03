import math

import numpy as np
import pytest

from fibble.belief import Belief
from fibble.env import AgentView, Step, play_game
from fibble.patterns import ALL_GREEN, NUM_PATTERNS, ONE_LIE, lies
from fibble.scoring import (
    entropy,
    expected_size,
    guess_stats,
    information_gain,
    pattern_histogram,
    pick_best,
    top_k,
    worst_case_size,
)
from fibble.strategies import make_strategy
from fibble.strategies.greedy import GreedyStrategy


def _greedy(name, matrix, **kwargs) -> GreedyStrategy:
    """make_strategy, narrowed to GreedyStrategy so tests can inspect its cache."""
    strat = make_strategy(name, matrix, **kwargs)
    assert isinstance(strat, GreedyStrategy)
    return strat


@pytest.fixture(scope="module", params=[True, False], ids=["fibble", "wordle"])
def small_belief(request, full_matrix, words):
    """A mid-game belief of a few dozen candidates, in each mode."""
    return _mid_game_belief(full_matrix, words, lying=request.param)


@pytest.fixture(scope="module")
def small_fibble_belief(full_matrix, words):
    return _mid_game_belief(full_matrix, words, lying=True)


def _mid_game_belief(full_matrix, words, lying):
    a = words.index_of("crane")
    b = Belief.initial(full_matrix, lying)
    # Honest rows narrow B much faster, so Wordle gets one guess instead of two.
    for w in ("soare", "until") if lying else ("soare",):
        g = words.index_of(w)
        true_row = int(full_matrix[g, a])
        row = lies(true_row)[3].row if lying else true_row
        b = b.after(g, row)
    assert 5 < len(b) < 300
    return b


def _sample_guesses(belief, words):
    """Some guesses in B (they can win) and some outside it."""
    inside = belief.candidates[:3].tolist()
    outside = [words.index_of(w) for w in ("salet", "fuzzy", "mamma")]
    return inside + [g for g in outside if g not in belief]


def _brute_outcomes(belief, g):
    """Reference P(row | g), P(win | g) and |B'(row)|, from lies() and Belief.after.

    Shares no code with the vectorized scoring.
    """
    n = len(belief)
    p_rows: dict[int, float] = {}
    p_win = 0.0
    for a in belief.candidates.tolist():
        if a == g:
            p_win += 1 / n
            continue
        t = int(belief.matrix[g, a])
        options = [lie.row for lie in lies(t)] if belief.lying else [t]
        for o in options:
            p_rows[o] = p_rows.get(o, 0.0) + 1 / (n * len(options))
    sizes = {o: len(belief.after(g, o)) for o in p_rows}
    return p_rows, p_win, sizes


def test_one_lie_matrix_rows_sum_to_one():
    assert ONE_LIE.shape == (NUM_PATTERNS, NUM_PATTERNS)
    assert np.allclose(ONE_LIE.sum(axis=1), 1.0)
    assert set(np.unique(ONE_LIE)) == {0.0, 0.1}


def test_histogram_matches_direct_count(small_belief, words):
    hist = pattern_histogram(small_belief.matrix, small_belief.candidates)
    for g in _sample_guesses(small_belief, words):
        others = small_belief.candidates[small_belief.candidates != g]
        expected = np.bincount(small_belief.matrix[g, others], minlength=NUM_PATTERNS)
        assert np.array_equal(hist[g], expected)
        assert hist[g].sum() == len(small_belief) - (g in small_belief)


def test_counts_are_posterior_sizes(small_belief, words):
    stats = guess_stats(small_belief)
    for g in _sample_guesses(small_belief, words):
        _, _, sizes = _brute_outcomes(small_belief, g)
        for o, size in sizes.items():
            assert stats.counts[g, o] == size
        # Rows that can't be shown have no candidates.
        unreachable = np.setdiff1d(np.arange(NUM_PATTERNS), list(sizes))
        assert (stats.counts[g, unreachable] == 0).all()


def test_counts_exact_on_full_belief(full_matrix, words):
    # The largest counts come from the full B. Check that the float32 matmul is
    # still exact there.
    b = Belief.initial(full_matrix, lying=True)
    stats = guess_stats(b)
    g = words.index_of("soare")
    for o in (0, 1, 81, 241):
        assert stats.counts[g, o] == len(b.after(g, o))


def test_probabilities_sum_to_one(small_belief):
    stats = guess_stats(small_belief)
    total = stats.row_probs().sum(axis=1) + stats.win_probs()
    assert np.allclose(total, 1.0)


def test_entropy_and_expected_size_match_brute_force(small_belief, words):
    stats = guess_stats(small_belief)
    H, E = entropy(stats), expected_size(stats)
    for g in _sample_guesses(small_belief, words):
        p_rows, p_win, sizes = _brute_outcomes(small_belief, g)
        probs = list(p_rows.values()) + ([p_win] if p_win else [])
        assert H[g] == pytest.approx(-sum(p * math.log2(p) for p in probs), abs=1e-9)
        # A win leaves nothing to find.
        assert E[g] == pytest.approx(sum(p_rows[o] * sizes[o] for o in p_rows), abs=1e-9)
        assert worst_case_size(stats)[g] == max(sizes.values())


def test_information_gain_equals_entropy_in_wordle(full_matrix):
    b = Belief.initial(full_matrix, lying=False).after(0, 0)
    stats = guess_stats(b)
    assert np.array_equal(information_gain(stats), entropy(stats))


def test_information_gain_removes_liar_noise_in_fibble(small_fibble_belief):
    small_belief = small_fibble_belief
    stats = guess_stats(small_belief)
    H, info = entropy(stats), information_gain(stats)
    noise = math.log2(10)
    n = len(small_belief)
    out_b, in_b = ~stats.in_b, stats.in_b
    assert np.allclose(info[out_b], H[out_b] - noise, atol=1e-12)
    assert np.allclose(info[in_b], H[in_b] - (1 - 1 / n) * noise, atol=1e-12)


def _brute_mutual_information(belief, g):
    """I(answer; shown row) = H(shown) - H(shown | answer), by enumerating every
    (candidate, lie) pair, each with probability 1/(k·|B|), plus the win."""
    n = len(belief)
    joint: dict[tuple[int, int | str], float] = {}  # (answer, outcome) -> probability
    for a in belief.candidates.tolist():
        if a == g:
            joint[(a, "win")] = 1 / n
            continue
        t = int(belief.matrix[g, a])
        options = [lie.row for lie in lies(t)] if belief.lying else [t]
        for o in options:
            joint[(a, o)] = joint.get((a, o), 0.0) + 1 / (n * len(options))
    p_outcome: dict[int | str, float] = {}
    for (_, o), p in joint.items():
        p_outcome[o] = p_outcome.get(o, 0.0) + p
    h_shown = -sum(p * math.log2(p) for p in p_outcome.values())
    # H(shown | answer) = Σ_a P(a) · H(shown | a), with P(shown | a) = joint / P(a)
    h_given = -sum(p * math.log2(p * n) for p in joint.values())
    return h_shown - h_given


def test_information_gain_matches_brute_force(small_belief, words):
    stats = guess_stats(small_belief)
    info = information_gain(stats)
    guesses = _sample_guesses(small_belief, words)
    assert any(g in small_belief for g in guesses)
    assert any(g not in small_belief for g in guesses)
    for g in guesses:
        assert info[g] == pytest.approx(_brute_mutual_information(small_belief, g), abs=1e-9)


def test_information_gain_prefers_the_winning_guess_in_the_two_candidate_case(full_matrix, words):
    # The example from the review: B = {P, Q}. Guessing P wins half the time;
    # a word that separates P and Q never wins. Both give exactly 1 bit about
    # the answer, so information gain ties them and the tie-break picks P.
    # Raw entropy would pick the separating word instead (4.32 vs 2.66 bits).
    p, q = words.index_of("crane"), words.index_of("crate")
    b = Belief(full_matrix, np.array(sorted([p, q])), lying=True)
    stats = guess_stats(b)
    info, H = information_gain(stats), entropy(stats)
    assert info[p] == pytest.approx(1.0)
    assert info.max() == pytest.approx(1.0)
    assert pick_best(info, stats.in_b, maximize=True) in (p, q)
    assert pick_best(H, stats.in_b, maximize=True) not in (p, q)


def test_wordle_openers_match_published_values(full_matrix, words):
    # Known results for the 2,315-answer list with all 12,972 guesses: SOARE has
    # the most entropy (5.886 bits), ROATE the smallest expected candidate set
    # (60.42), as in 3Blue1Brown's Wordle analysis.
    stats = guess_stats(Belief.initial(full_matrix, lying=False))
    H, E = entropy(stats), expected_size(stats)
    assert words.guesses[pick_best(H, stats.in_b, maximize=True)] == "soare"
    assert H[words.index_of("soare")] == pytest.approx(5.886, abs=5e-4)
    assert words.guesses[pick_best(E, stats.in_b, maximize=False)] == "roate"
    assert E[words.index_of("roate")] == pytest.approx(60.42, abs=5e-3)


def test_tie_break_prefers_candidates_then_lowest_index():
    scores = np.array([1.0, 3.0, 3.0, 3.0, 2.0])
    in_b = np.array([False, False, True, True, False])
    assert pick_best(scores, in_b, maximize=True) == 2
    assert pick_best(scores, np.zeros(5, bool), maximize=True) == 1
    assert pick_best(scores, in_b, maximize=False) == 0
    assert top_k(scores, in_b, 4, maximize=True).tolist() == [2, 3, 1, 4]


def test_tie_break_ignores_float_noise():
    scores = np.array([5.0, 5.0 + 1e-14])
    assert pick_best(scores, np.array([True, False]), maximize=True) == 0


def test_win_is_not_an_all_green_row(full_matrix):
    # Guess rows past the answers can never be all green, so checking every
    # row states the rule completely and costs nothing.
    b = Belief.initial(full_matrix, lying=True)
    hist = pattern_histogram(full_matrix, b.candidates)
    assert (hist[:, ALL_GREEN] == 0).all()


# --- strategies --------------------------------------------------------------


@pytest.mark.parametrize("name", ["s2", "s3"])
def test_greedy_picks_the_last_candidate(full_matrix, name):
    strat = make_strategy(name, full_matrix)
    b = Belief(full_matrix, np.array([42]), lying=True)
    assert strat.choose(AgentView(b, (Step(0, 0),), 3, np.random.default_rng())) == 42


@pytest.mark.parametrize("name", ["s2", "s3", "s4", "s5"])
def test_guesses_a_candidate_when_two_remain(full_matrix, words, name):
    # B = {P, Q}. Guessing a candidate needs 1.5 guesses on average; a word that
    # always separates them needs 2.0. Every strategy must guess a candidate.
    # For S4 this checks the whole decision, not only the E2 shortcut.
    p, q = words.index_of("crane"), words.index_of("crate")
    for lying in (True, False):
        b = Belief(full_matrix, np.array(sorted([p, q])), lying)
        strat = make_strategy(name, full_matrix)
        assert strat.choose(AgentView(b, (Step(0, 0),), 3, np.random.default_rng())) in (p, q)


@pytest.mark.parametrize("name", ["s2", "s3"])
def test_greedy_memoizes_by_history(full_matrix, words, name):
    strat = _greedy(name, full_matrix)
    a = words.index_of("crane")
    r1 = play_game(strat, full_matrix, a, "random", seed=0)
    cached = len(strat._cache)
    r2 = play_game(strat, full_matrix, a, "random", seed=0)
    assert len(strat._cache) == cached  # the replay hits the cache every move
    assert [t.guess for t in r1.turns] == [t.guess for t in r2.turns]

    # A different answer reuses the stored opening: (Fibble, empty history) is
    # computed once. This is the case that saves the most time.
    r3 = play_game(strat, full_matrix, words.index_of("ghost"), "random", seed=0)
    assert r3.turns[0].guess == r1.turns[0].guess
    assert sum(1 for key in strat._cache if key == (True, ())) == 1


@pytest.mark.parametrize("name", ["s2", "s3"])
def test_cache_off_gives_the_same_guesses(full_matrix, words, name):
    cached = make_strategy(name, full_matrix)
    uncached = _greedy(name, full_matrix, use_cache=False)
    a = words.index_of("crane")
    r1 = play_game(cached, full_matrix, a, "random", seed=1)
    r2 = play_game(uncached, full_matrix, a, "random", seed=1)
    assert [t.guess for t in r1.turns] == [t.guess for t in r2.turns]
    assert uncached._cache == {}


def test_greedy_rejects_a_different_matrix(full_matrix):
    strat = make_strategy("s2", full_matrix)
    other = full_matrix.copy()
    view = AgentView(Belief.initial(other, True), (), 8, np.random.default_rng())
    with pytest.raises(ValueError, match="different pattern matrix"):
        strat.choose(view)


def test_memo_separates_wordle_and_fibble(full_matrix):
    strat = _greedy("s2", full_matrix)
    rng = np.random.default_rng()
    g_fib = strat.choose(AgentView(Belief.initial(full_matrix, True), (), 8, rng))
    g_wor = strat.choose(AgentView(Belief.initial(full_matrix, False), (), 6, rng))
    assert len(strat._cache) == 2
    assert {g_fib, g_wor} <= set(range(full_matrix.shape[0]))


@pytest.mark.parametrize("name", ["s2", "s3"])
@pytest.mark.parametrize("mode", ["wordle", "random", "adversarial"])
def test_greedy_plays_valid_games(full_matrix, words, name, mode):
    strat = make_strategy(name, full_matrix)
    for a in range(0, words.num_answers, 331):
        rec = play_game(strat, full_matrix, a, mode, seed=0)
        for t in rec.turns:
            if t.b_before == 1:
                assert t.true_row == ALL_GREEN  # one candidate left: guess it, win
        if mode == "wordle":
            assert rec.won  # greedy solvers always solve Wordle well within 6

import numpy as np
import pytest

from fibble.belief import Belief
from fibble.env import AgentView, Step, play_game
from fibble.patterns import ALL_GREEN, lies
from fibble.scoring import expected_size, guess_stats, pattern_histogram, worst_case_size
from fibble.strategies import make_strategy
from fibble.strategies.minimax import Minimax


def _belief(full_matrix, words, guesses, answer="crane", lying=True):
    a = words.index_of(answer)
    b = Belief.initial(full_matrix, lying)
    for w in guesses:
        g = words.index_of(w)
        t = int(full_matrix[g, a])
        b = b.after(g, lies(t)[3].row if lying else t)
    return b


@pytest.fixture(
    scope="module",
    params=[
        (True, ()),
        (True, ("soare",)),
        (True, ("soare", "until")),
        (False, ()),
        (False, ("soare",)),
    ],
    ids=["fibble-2315", "fibble-1", "fibble-2", "wordle-2315", "wordle-1"],
)
def belief(request, full_matrix, words):
    lying, guesses = request.param
    return _belief(full_matrix, words, guesses, lying=lying)


def _reference_pick(b):
    """Score every guess with the scoring module and pick the best, no pruning."""
    stats = guess_stats(b)
    score = np.round(worst_case_size(stats) + expected_size(stats) / (len(b) + 1), 9)
    return int(np.lexsort((np.arange(len(score)), ~stats.in_b, score))[0])


def test_matches_the_unpruned_reference(full_matrix, belief):
    pruned = Minimax(full_matrix)
    assert pruned.search(belief) == _reference_pick(belief)
    assert Minimax(full_matrix, prune=False).search(belief) == _reference_pick(belief)
    # The pick is a true minimax guess: no guess has a smaller worst case.
    worst = worst_case_size(guess_stats(belief))
    assert worst[pruned.search(belief)] == worst.min()


def test_lower_bound_never_exceeds_the_worst_case(full_matrix, belief):
    hist = pattern_histogram(belief.matrix, belief.candidates)
    bound = Minimax.lower_bounds(hist)
    worst = worst_case_size(guess_stats(belief))
    assert (bound <= worst).all()
    if not belief.lying:
        assert np.array_equal(bound, worst)  # exact in Wordle


def test_pruning_scores_only_the_chunks_holding_the_best_bound(full_matrix, words):
    # Wordle: the bound is exact, so S5 scores every guess tied on the best worst
    # case (they can still differ on expected size) and the rest of their last
    # chunk, and nothing more.
    s = Minimax(full_matrix)
    b = _belief(full_matrix, words, ("soare",), lying=False)
    s.search(b)
    worst = worst_case_size(guess_stats(b))
    n_best = int((worst == worst.min()).sum())
    whole_chunks = -(-n_best // s.chunk) * s.chunk
    assert s.last_scored == min(whole_chunks, full_matrix.shape[0])
    # Fibble: the bound is looser, but this position still skips some guesses.
    s.search(_belief(full_matrix, words, ("soare", "until")))
    assert s.last_scored < full_matrix.shape[0]
    assert s.scored_total < s.considered_total


def test_wordle_minimax_opener(full_matrix, words):
    # Known result for the 2,315-answer list: RAISE and ARISE both leave at most
    # 168 candidates. ARISE has the lower index, so the index tie-break alone
    # would pick it; RAISE wins only through the expected-size term.
    b = Belief.initial(full_matrix, lying=False)
    g = Minimax(full_matrix).search(b)
    assert words.guesses[g] == "raise"
    stats = guess_stats(b)
    worst, exp = worst_case_size(stats), expected_size(stats)
    arise = words.index_of("arise")
    assert worst[g] == worst[arise] == worst.min() == 168
    assert stats.in_b[arise] and arise < g
    assert exp[g] < exp[arise]


def test_pick_has_smallest_expected_size_among_minimax_guesses(full_matrix, belief):
    stats = guess_stats(belief)
    worst, exp = worst_case_size(stats), expected_size(stats)
    tied = worst == worst.min()
    pick = Minimax(full_matrix).search(belief)
    assert tied[pick]
    assert exp[pick] == pytest.approx(exp[tied].min(), abs=1e-9)


@pytest.mark.parametrize("chunk", [1, 7, 100_000])
def test_chunk_size_does_not_change_the_pick(full_matrix, words, chunk):
    # chunk=1 checks the cut-off before every guess; 100,000 means one chunk.
    b = _belief(full_matrix, words, ("soare", "until"))
    assert Minimax(full_matrix, chunk=chunk).search(b) == _reference_pick(b)


def test_rejects_bad_chunk(full_matrix):
    with pytest.raises(ValueError):
        Minimax(full_matrix, chunk=0)


@pytest.mark.parametrize("mode", ["wordle", "random", "adversarial"])
def test_plays_valid_games(full_matrix, words, mode):
    strat = make_strategy("s5", full_matrix)
    for a in range(0, words.num_answers, 463):
        rec = play_game(strat, full_matrix, a, mode, seed=0)
        for t in rec.turns:
            if t.b_before == 1:
                assert t.true_row == ALL_GREEN  # one candidate left: guess it, win
        if mode == "wordle":
            assert rec.won


def test_cache_does_not_change_choices(full_matrix, words):
    b1 = _belief(full_matrix, words, ("soare", "until"))
    b2 = _belief(full_matrix, words, ("soare", "until"), answer="ghost")
    rng = np.random.default_rng(0)
    h1, h2 = (Step(1, 1),), (Step(2, 2),)
    fresh = [Minimax(full_matrix).choose(AgentView(b, h, 8, rng)) for b, h in ((b1, h1), (b2, h2))]
    for strat in (Minimax(full_matrix), Minimax(full_matrix, use_cache=False)):
        for _ in range(2):
            got = [strat.choose(AgentView(b, h, 8, rng)) for b, h in ((b1, h1), (b2, h2))]
            assert got == fresh

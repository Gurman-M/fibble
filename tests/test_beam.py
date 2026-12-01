import numpy as np
import pytest

from fibble.belief import Belief
from fibble.env import AgentView, Step, play_game
from fibble.heuristic import Heuristic
from fibble.patterns import ALL_GREEN, lies
from fibble.scoring import guess_stats, information_gain, top_k
from fibble.strategies import make_strategy
from fibble.strategies.beam import BeamExpectimax

# A fixed made-up h, so these tests don't depend on the fitted data files.
H = Heuristic(np.array([1.0, 2.0, 10.0, 100.0, 3000.0]), np.array([1.0, 1.5, 2.4, 3.3, 4.6]), {})
HS = {True: H, False: H}
RNG = np.random.default_rng(0)


def s4(matrix, **kw):
    """S4 with the test h and no opening book (tests never read data/s4_openings.json)."""
    kw.setdefault("opening_book", None)
    return BeamExpectimax(matrix, heuristics=HS, **kw)


def view(b, history=()):
    """An AgentView for ``b``. The strategies cache by (mode, history), so when one
    object sees several beliefs of the same mode, give each a different history."""
    return AgentView(b, history, 8, RNG)


def _late_belief(full_matrix, words, answer, lying):
    """A late-game belief: three lying rows in Fibble, one honest row in Wordle."""
    a = words.index_of(answer)
    b = Belief.initial(full_matrix, lying)
    for w in ("soare", "until", "champ") if lying else ("soare",):
        g = words.index_of(w)
        t = int(full_matrix[g, a])
        b = b.after(g, lies(t)[3].row if lying else t)
    return b


@pytest.fixture(scope="module", params=[True, False], ids=["fibble", "wordle"])
def tiny_belief(request, full_matrix, words):
    """A late-game belief of a handful of candidates, in each mode (3 and 19)."""
    b = _late_belief(full_matrix, words, "crane", request.param)
    assert 3 <= len(b) <= 40, len(b)
    return b


@pytest.fixture(scope="module")
def other_tiny_belief(full_matrix, words, tiny_belief):
    """A second small belief of the same mode, with different candidates (8 and 7)."""
    b = _late_belief(full_matrix, words, "ghost", tiny_belief.lying)
    assert 3 <= len(b) <= 40 and not np.array_equal(b.candidates, tiny_belief.candidates)
    return b


def test_names_and_options(full_matrix):
    assert make_strategy("s4", full_matrix).name == "s4-p100"  # pooled by default
    assert s4(full_matrix, pool=None).name == "s4-exact"
    assert s4(full_matrix, k=5).name == "s4-k5-p100"
    assert s4(full_matrix, pool=20).name == "s4-p20"
    assert s4(full_matrix, k=5, pool=None).name == "s4-k5-exact"
    with pytest.raises(ValueError):
        s4(full_matrix, k=0)
    with pytest.raises(ValueError):
        s4(full_matrix, pool=-1)


@pytest.mark.parametrize("lying", [True, False])
def test_small_set_shortcuts_match_the_full_computation(full_matrix, words, lying):
    strat = s4(full_matrix, pool=None)
    for pair in (("crane", "crate"), ("ghost", "plumb"), ("aback", "zonal")):
        cands = np.array(sorted(words.index_of(w) for w in pair))
        b = Belief(full_matrix, cands, lying)
        assert strat.follow_up_value(b) == pytest.approx(1.5)
        assert strat.follow_up(b) == 1.5
        one = Belief(full_matrix, cands[:1], lying)
        assert strat.follow_up_value(one) == pytest.approx(1.0)


def _brute_e2(full_matrix, b):
    """E2(B') with an independent S2 object and lies enumerated by hand."""
    if len(b) == 1:
        return 1.0
    g2 = make_strategy("s2", full_matrix, use_cache=False).choose(view(b))
    n, value = len(b), 1.0
    for a in b.candidates.tolist():
        if a == g2:
            continue  # win: nothing more to pay
        t = int(full_matrix[g2, a])
        rows = [lie.row for lie in lies(t)] if b.lying else [t]
        for o in rows:
            value += 1 / (n * len(rows)) * H(len(b.after(g2, o)))
    return value


def test_expected_guesses_matches_brute_force(full_matrix, tiny_belief):
    # The exact version (pool=None) against an exact brute force.
    b = tiny_belief
    stats = guess_stats(b)
    strat = s4(full_matrix, pool=None)
    for g in top_k(information_gain(stats), stats.in_b, 3, maximize=True).tolist():
        expected, n = 1.0, len(b)
        for a in b.candidates.tolist():
            if a == g:
                continue
            t = int(full_matrix[g, a])
            rows = [lie.row for lie in lies(t)] if b.lying else [t]
            for o in rows:
                expected += 1 / (n * len(rows)) * _brute_e2(full_matrix, b.after(g, o))
        assert strat.expected_guesses(b, stats, g) == pytest.approx(expected, abs=1e-9)


def test_beam_of_one_plays_s2s_guess(full_matrix, words, tiny_belief):
    # With k = 1 the beam holds only S2's choice, so S4 must play it.
    s2 = make_strategy("s2", full_matrix, use_cache=False)
    for b in (tiny_belief, Belief.initial(full_matrix, True).after(words.index_of("soare"), 0)):
        assert s4(full_matrix, k=1, pool=0).choose(view(b)) == s2.choose(view(b))


def test_pool_covering_every_guess_is_exact(full_matrix, tiny_belief):
    b = tiny_belief
    stats = guess_stats(b)
    beam = top_k(information_gain(stats), stats.in_b, 3, maximize=True).tolist()
    exact = s4(full_matrix, k=3, pool=None)
    pooled = s4(full_matrix, k=3, pool=full_matrix.shape[0])
    pick = pooled.choose(view(b))  # also sets this move's pool
    for g in beam:
        assert pooled.expected_guesses(b, stats, g) == pytest.approx(
            exact.expected_guesses(b, stats, g), abs=1e-12
        )
    assert pick == exact.choose(view(b))


def test_s4_never_scores_worse_than_s2s_guess_by_its_own_measure(full_matrix, tiny_belief):
    b = tiny_belief
    stats = guess_stats(b)
    strat = s4(full_matrix, k=5)
    beam = top_k(information_gain(stats), stats.in_b, 5, maximize=True).tolist()
    pick = strat.choose(view(b))
    values = {g: strat.expected_guesses(b, stats, g) for g in beam}
    assert values[pick] == pytest.approx(min(values.values()))
    assert values[pick] <= values[beam[0]] + 1e-12  # beam[0] is S2's guess


# --- caches never change a choice ----------------------------------------------


@pytest.mark.parametrize("pool", [None, 20], ids=["exact", "pool20"])
def test_cache_never_changes_a_choice(full_matrix, tiny_belief, other_tiny_belief, pool):
    # One object reused across beliefs (cache on), one with the cache off, and a
    # fresh object per belief must all agree, in both orders.
    b1, b2 = tiny_belief, other_tiny_belief
    h1, h2 = (Step(1, 1),), (Step(2, 2),)
    fresh = [s4(full_matrix, k=3, pool=pool).choose(view(b, h)) for b, h in ((b1, h1), (b2, h2))]
    reused = s4(full_matrix, k=3, pool=pool)
    uncached = s4(full_matrix, k=3, pool=pool, use_cache=False)
    for strat in (reused, uncached):
        for _ in range(2):  # a second pass hits the move cache (when on)
            assert [strat.choose(view(b1, h1)), strat.choose(view(b2, h2))] == fresh


@pytest.mark.parametrize("pool", [None, 20], ids=["exact", "pool20"])
def test_earlier_moves_do_not_change_a_later_choice(
    full_matrix, tiny_belief, other_tiny_belief, pool
):
    # Pool: the follow-up cache must be cleared between moves, or values from one
    # move's pool leak into the next. Exact: the follow-up cache persists across
    # moves, and stored values must never change a choice.
    used = s4(full_matrix, k=3, pool=pool)
    used.choose(view(other_tiny_belief, (Step(1, 1),)))  # fills the follow-up cache
    fresh = s4(full_matrix, k=3, pool=pool)
    h = (Step(2, 2),)  # a history not used above
    assert used.choose(view(tiny_belief, h)) == fresh.choose(view(tiny_belief, h))


# --- full games ------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["wordle", "random", "adversarial"])
def test_plays_valid_games(full_matrix, words, mode):
    strat = s4(full_matrix, k=3, pool=20)
    for a in range(0, words.num_answers, 773):
        rec = play_game(strat, full_matrix, a, mode, seed=0)
        for t in rec.turns:
            if t.b_before == 1:
                assert t.true_row == ALL_GREEN  # one candidate left: guess it, win
        if mode == "wordle":
            assert rec.won


def test_game_is_the_same_with_and_without_caches(full_matrix, words):
    a = words.index_of("ghost")
    reused = s4(full_matrix, k=3, pool=20)
    games = [
        play_game(reused, full_matrix, a, "random", seed=4),
        play_game(reused, full_matrix, a, "random", seed=4),  # same object again
        play_game(s4(full_matrix, k=3, pool=20, use_cache=False), full_matrix, a, "random", 4),
    ]
    guesses = [[t.guess for t in g.turns] for g in games]
    assert guesses[0] == guesses[1] == guesses[2]

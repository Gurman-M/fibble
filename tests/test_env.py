from dataclasses import replace

import numpy as np
import pytest

from fibble.belief import Belief
from fibble.env import (
    AgentView,
    AnswerEliminatedError,
    Game,
    NoLiar,
    Step,
    game_rngs,
    play_game,
)
from fibble.patterns import ALL_GREEN, GREY, HAMMING, YELLOW, Lie, decode, encode, lies
from fibble.strategies import _CLASSES, STRATEGIES, make_strategy


class Fixed:
    """Plays the given guess indices in order, repeating the last one."""

    name = "fixed"

    def __init__(self, guesses, use_rng=False):
        self.guesses = guesses
        self.use_rng = use_rng
        self.views: list[AgentView] = []

    def choose(self, view):
        self.views.append(view)
        if self.use_rng:
            view.rng.random(17)  # consume agent randomness; must not affect the liar
        return self.guesses[min(len(view.history), len(self.guesses) - 1)]


def _without_times(record):
    return [replace(t, move_time_s=0.0) for t in record.turns]


@pytest.fixture(scope="module")
def s1(full_matrix):
    return make_strategy("s1", full_matrix)


@pytest.mark.parametrize(
    "mode,limit", [("wordle", 6), ("random", 8), ("adversarial", 8), ("random", 3)]
)
def test_guess_limits(full_matrix, words, mode, limit):
    wrong = words.num_guesses - 1  # an extra guess, never an answer
    answer = words.index_of("crane")
    max_guesses = 3 if limit == 3 else None
    rec = play_game(Fixed([wrong]), full_matrix, answer, mode, seed=0, max_guesses=max_guesses)
    assert rec.num_guesses == limit
    assert not rec.won


def test_correct_guess_ends_game_without_a_lie(full_matrix, words):
    a = words.index_of("crane")
    rec = play_game(Fixed([a]), full_matrix, a, "random", seed=0)
    assert rec.won and rec.num_guesses == 1
    t = rec.turns[0]
    assert t.true_row == t.shown_row == ALL_GREEN
    assert t.lie_tile is None


@pytest.mark.parametrize("mode", ["wordle", "random", "adversarial"])
def test_every_row_has_exactly_the_right_number_of_lies(full_matrix, words, s1, mode):
    for a in range(0, words.num_answers, 23):
        rec = play_game(s1, full_matrix, a, mode, seed=0)
        for t in rec.turns:
            if t.true_row == ALL_GREEN:
                continue
            if mode == "wordle":
                assert t.shown_row == t.true_row and t.lie_tile is None
            else:
                assert HAMMING[t.true_row, t.shown_row] == 1
                assert t.lie_tile is not None


@pytest.mark.parametrize("mode", ["wordle", "random", "adversarial"])
def test_b_sizes_chain_and_never_grow(full_matrix, words, s1, mode):
    for a in range(0, words.num_answers, 97):
        rec = play_game(s1, full_matrix, a, mode, seed=3)
        assert rec.turns[0].b_before == words.num_answers
        for prev, nxt in zip(rec.turns, rec.turns[1:]):
            assert prev.b_after == nxt.b_before
            assert prev.b_after <= prev.b_before


@pytest.mark.parametrize("mode", ["wordle", "random", "adversarial"])
def test_same_seed_same_game(full_matrix, words, s1, mode):
    # S1 draws from the agent RNG and the random liar from its own, so this
    # covers both streams.
    for a in (words.index_of("crane"), 0, words.num_answers - 1):
        r1 = play_game(s1, full_matrix, a, mode, seed=7)
        r2 = play_game(s1, full_matrix, a, mode, seed=7)
        assert (r1.won, r1.seed, _without_times(r1)) == (r2.won, r2.seed, _without_times(r2))


def test_liar_unaffected_by_agent_randomness(full_matrix, words):
    # Paired comparisons: the same guesses get the same lies, whatever the agent's RNG does.
    guesses = [words.index_of(w) for w in ("salet", "corny", "build", "fight")]
    a = words.index_of("crane")
    r1 = play_game(Fixed(guesses), full_matrix, a, "random", seed=1)
    r2 = play_game(Fixed(guesses, use_rng=True), full_matrix, a, "random", seed=1)
    assert [t.shown_row for t in r1.turns] == [t.shown_row for t in r2.turns]


def test_different_seeds_give_different_lies(full_matrix, words):
    guesses = [words.index_of("salet")]
    shown = {
        play_game(Fixed(guesses), full_matrix, a, "random", seed=s).turns[0].shown_row
        for s in range(5)
        for a in range(3)
    }
    assert len(shown) > 3


def test_game_rngs_are_independent_streams():
    liar, agent = game_rngs(0, 0)
    assert liar.random() != agent.random()


def test_adversarial_liar_picks_first_largest(full_matrix, words, s1):
    for a in range(0, words.num_answers, 151):
        rec = play_game(s1, full_matrix, a, "adversarial", seed=0)
        b = Belief.initial(full_matrix, lying=True)
        for t in rec.turns:
            if t.true_row == ALL_GREEN:
                break
            sizes = [len(b.after(t.guess, lie.row)) for lie in lies(t.true_row)]
            first_max = lies(t.true_row)[sizes.index(max(sizes))]
            assert (t.lie_tile, t.lie_colour, t.shown_row) == tuple(first_max)
            b = b.after(t.guess, t.shown_row)
            assert len(b) == t.b_after


def test_agent_sees_only_shown_rows(full_matrix, words):
    guesses = [words.index_of(w) for w in ("salet", "corny", "build")]
    strat = Fixed(guesses)
    rec = play_game(strat, full_matrix, words.index_of("crane"), "random", seed=0)
    last_view = strat.views[-1]
    assert last_view.history == tuple(Step(t.guess, t.shown_row) for t in rec.turns[:-1])
    assert last_view.guesses_left == 8 - (len(rec.turns) - 1)


def test_missing_lie_in_fibble_trips_the_answer_check(full_matrix, words):
    # A liar that tells the truth in Fibble mode breaks the one-lie assumption,
    # so the filter removes the true answer, and the game must catch that.
    game = Game(full_matrix, words.index_of("crane"), "random")
    game.liar = NoLiar()  # deliberately wrong for this mode
    with pytest.raises(AnswerEliminatedError):
        game.step(words.index_of("salet"))


@pytest.mark.parametrize(
    "mode,liar",
    [("wordle", "NoLiar"), ("random", "RandomLiar"), ("adversarial", "AdversarialLiar")],
)
def test_game_builds_the_liar_for_its_mode(full_matrix, mode, liar):
    assert type(Game(full_matrix, 0, mode).liar).__name__ == liar


class _ScriptedLiar:
    def __init__(self, lie):
        self.lie = lie

    def choose_lie(self, guess, true_row, belief):
        return self.lie


def test_four_green_trap_is_not_a_win(full_matrix, words, one_letter_apart):
    # Shown row is four greens and a yellow, one tile from all-green. The game must
    # carry on, the guess must leave B, and the trace must not say "solved".
    g, a = one_letter_apart
    true = list(decode(int(full_matrix[g, a])))
    tile = true.index(GREY)
    shown = true.copy()
    shown[tile] = YELLOW
    game = Game(full_matrix, a, "random")
    game.liar = _ScriptedLiar(Lie(tile, YELLOW, encode(shown)))

    turn = game.step(g)

    assert not game.won and not game.over
    assert turn.true_row != ALL_GREEN and turn.shown_row == encode(shown)
    assert g not in game.belief and a in game.belief
    assert "solved" not in game.record("test").format(words)


def test_step_rejects_bad_input(full_matrix, words):
    a = words.index_of("crane")
    game = Game(full_matrix, a, "wordle")
    with pytest.raises(ValueError):
        game.step(full_matrix.shape[0])
    game.step(a)
    with pytest.raises(RuntimeError):
        game.step(a)
    with pytest.raises(ValueError):
        Game(full_matrix, a, "fibble")
    with pytest.raises(ValueError):
        Game(full_matrix, a, "random", max_guesses=0)


def test_format_and_to_dict(full_matrix, words, s1):
    rec = play_game(s1, full_matrix, words.index_of("crane"), "random", seed=0)
    text = rec.format(words)
    assert "CRANE" in text and len(text.splitlines()) == rec.num_guesses + 1
    d = rec.to_dict(words)
    assert d["answer"] == "crane" and len(d["turns"]) == rec.num_guesses
    assert all(isinstance(t["shown_row"], str) for t in d["turns"])


def test_s1_guesses_a_candidate(full_matrix, s1):
    b = Belief.initial(full_matrix, lying=True).after(100, 0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert s1.choose(AgentView(b, (), 8, rng)) in b


def test_unknown_strategy(full_matrix):
    with pytest.raises(ValueError):
        make_strategy("s99", full_matrix)


def test_registry_keys_match_strategy_names(full_matrix):
    # A duplicate name would silently drop a class from the dict, so check the count too.
    assert len(STRATEGIES) == len(_CLASSES)
    for key, cls in STRATEGIES.items():
        assert cls.name == key
        # An instance may add its options to the name (S4: "s4-p100"), but it
        # must start with the registry key so results stay traceable.
        name = make_strategy(key, full_matrix).name
        assert name == key or name.startswith(key + "-")

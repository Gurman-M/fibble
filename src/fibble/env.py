"""The game simulator: one game of Wordle or Fibble between a strategy and a liar.

Modes:

* ``wordle``: honest feedback, 6 guesses (the control).
* ``random``: Fibble, 8 guesses. The liar picks one of the 10 single-tile lies
  uniformly at random.
* ``adversarial``: Fibble, 8 guesses. The liar picks the lie that leaves the
  most candidates, breaking ties by the fixed order of ``patterns.lies``.

Seeding: each game builds two independent RNGs from ``(seed, answer)``, one for
the liar and one for the agent. Each game therefore gives the liar the same
random stream whichever strategy plays and whatever order games run in. On turn
k, the random liar uses the same random number for every strategy (common random
numbers), which reduces noise in paired comparisons. The lies themselves are only
identical while the guesses are identical: different guesses give different true
rows, and the same random number then selects a different lie. The agent having
its own stream means a strategy that uses randomness can't shift the liar's
numbers. Results are also identical with or without multiprocessing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np

from fibble.belief import Belief
from fibble.patterns import ALL_GREEN, Lie, lies, parse, render

if TYPE_CHECKING:
    from fibble.strategies.base import Strategy
    from fibble.words import WordLists

MODES = ("wordle", "random", "adversarial")
MAX_GUESSES = {"wordle": 6, "random": 8, "adversarial": 8}
_COLOUR_NAMES = ("grey", "yellow", "green")


class AnswerEliminatedError(AssertionError):
    """The belief update removed the true answer, which should be impossible."""


# ---------------------------------------------------------------------------
# What the agent sees, and what the trace records
# ---------------------------------------------------------------------------


class Step(NamedTuple):
    """One past row as the agent sees it: the guess and the (possibly false) row shown."""

    guess: int
    row: int


@dataclass(frozen=True)
class AgentView:
    """Everything a strategy may use to choose its next guess.

    It deliberately leaves out the true rows and which tile lied (partial
    observability). Those are only in the Turn records used for traces.
    """

    belief: Belief
    history: tuple[Step, ...]
    guesses_left: int
    rng: np.random.Generator
    """The agent's own per-game RNG, separate from the liar's."""


@dataclass(frozen=True)
class Turn:
    """Full record of one turn, for traces and analysis. Not shown to the agent."""

    guess: int
    true_row: int
    shown_row: int
    lie_tile: int | None
    """0-based tile that lied, or None (if playing Wordle mode or the guess matched the answer)."""
    lie_colour: int | None
    b_before: int
    b_after: int
    move_time_s: float


@dataclass
class GameRecord:
    """One finished (or stopped) game: who played, against what, and every turn."""

    strategy: str
    env: str
    answer: int
    seed: int
    max_guesses: int
    turns: list[Turn] = field(default_factory=list)
    won: bool = False

    @property
    def num_guesses(self) -> int:
        return len(self.turns)

    @property
    def mean_move_time_s(self) -> float:
        return float(np.mean([t.move_time_s for t in self.turns])) if self.turns else 0.0

    def to_dict(self, words: WordLists) -> dict:
        """JSON-friendly form with words and emoji rows, used for trace files."""
        return {
            "strategy": self.strategy,
            "env": self.env,
            "answer": words.answers[self.answer],
            "seed": self.seed,
            "won": self.won,
            "guesses": self.num_guesses,
            "max_guesses": self.max_guesses,
            "turns": [
                {
                    "guess": words.guesses[t.guess],
                    "true_row": render(t.true_row),
                    "shown_row": render(t.shown_row),
                    "lie_tile": t.lie_tile,
                    "lie_colour": None if t.lie_colour is None else _COLOUR_NAMES[t.lie_colour],
                    "b_before": t.b_before,
                    "b_after": t.b_after,
                    "move_time_s": round(t.move_time_s, 6),
                }
                for t in self.turns
            ],
        }

    @classmethod
    def from_dict(cls, d: dict, words: WordLists) -> GameRecord:
        """The inverse of ``to_dict`` (move times keep their 6 rounded decimals)."""
        colours = {name: c for c, name in enumerate(_COLOUR_NAMES)}
        turns = [
            Turn(
                words.index_of(t["guess"]),
                parse(t["true_row"]),
                parse(t["shown_row"]),
                t["lie_tile"],
                None if t["lie_colour"] is None else colours[t["lie_colour"]],
                t["b_before"],
                t["b_after"],
                t["move_time_s"],
            )
            for t in d["turns"]
        ]
        answer = words.index_of(d["answer"])
        return cls(d["strategy"], d["env"], answer, d["seed"], d["max_guesses"], turns, d["won"])

    def format(self, words: WordLists) -> str:
        """Readable trace, one line per turn, for the terminal and the demo."""
        result = f"won in {self.num_guesses}" if self.won else f"lost ({self.max_guesses} used)"
        answer = words.answers[self.answer].upper()
        lines = [f"{self.strategy} | {self.env} | answer {answer} | seed {self.seed} | {result}"]
        for i, t in enumerate(self.turns, start=1):
            word = words.guesses[t.guess].upper()
            if t.true_row == ALL_GREEN:
                lines.append(f"{i:2}. {word}  {render(t.shown_row)}  solved")
                continue
            line = f"{i:2}. {word}  shown {render(t.shown_row)}  true {render(t.true_row)}"
            if t.lie_tile is not None and t.lie_colour is not None:  # always None together
                line += f"  lie: tile {t.lie_tile + 1} -> {_COLOUR_NAMES[t.lie_colour]:<6}"
            line += f"  |B| {t.b_before} -> {t.b_after}"
            lines.append(line)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Liars
# ---------------------------------------------------------------------------


class Liar(Protocol):
    """Chooses which lie to show; plugs into ``Game.liar``."""

    def choose_lie(self, guess: int, true_row: int, belief: Belief) -> Lie | None:
        """Pick the lie to show for a wrong guess. ``belief`` is B before this row."""
        ...


class NoLiar:
    """Wordle mode: always shows the true row."""

    def choose_lie(self, guess: int, true_row: int, belief: Belief) -> Lie | None:
        return None


class RandomLiar:
    """Picks one of the 10 single-tile lies uniformly at random."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def choose_lie(self, guess: int, true_row: int, belief: Belief) -> Lie | None:
        options = lies(true_row)
        return options[int(self.rng.integers(len(options)))]


class AdversarialLiar:
    """Picks the lie that leaves the agent the most candidates.

    B depends only on the guesses and rows so far, not on the strategy, so the
    environment's copy of B is exactly the same as the agent's B. Ties go to the
    first lie in ``patterns.lies`` order, because ``max`` keeps the first maximum.
    """

    def choose_lie(self, guess: int, true_row: int, belief: Belief) -> Lie | None:
        return max(lies(true_row), key=lambda lie: len(belief.after(guess, lie.row)))


def make_liar(mode: str, rng: np.random.Generator) -> Liar:
    """The liar for a mode: none (wordle), random (seeded by ``rng``) or adversarial."""
    if mode == "wordle":
        return NoLiar()
    if mode == "random":
        return RandomLiar(rng)
    if mode == "adversarial":
        return AdversarialLiar()
    raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")


# ---------------------------------------------------------------------------
# The game
# ---------------------------------------------------------------------------


class Game:
    """One game, played one guess at a time with ``step()``.

    ``play_game`` drives it with a strategy. The demo can drive it with a human
    guesser instead.

    The game builds its own liar from ``mode``, so the two always match. If a
    Wordle filter were paired with a lying liar, the true answer would be
    removed. Tests that need a deliberately broken liar replace ``game.liar``
    after construction.
    """

    def __init__(
        self,
        matrix: np.ndarray,
        answer: int,
        mode: str,
        seed: int = 0,
        max_guesses: int | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        if not 0 <= answer < matrix.shape[1]:
            raise ValueError(f"answer index out of range: {answer}")
        if max_guesses is not None and max_guesses < 1:
            raise ValueError(f"max_guesses must be at least 1, got {max_guesses}")
        self.matrix = matrix
        self.answer = answer
        self.mode = mode
        self.seed = seed
        liar_rng, self.agent_rng = game_rngs(seed, answer)
        self.liar: Liar = make_liar(mode, liar_rng)
        self.max_guesses = max_guesses or MAX_GUESSES[mode]
        self.belief = Belief.initial(matrix, lying=mode != "wordle")
        self.turns: list[Turn] = []
        self.won = False

    @property
    def over(self) -> bool:
        """True once the game is won or the guess limit is reached."""
        return self.won or len(self.turns) >= self.max_guesses

    @property
    def guesses_left(self) -> int:
        return self.max_guesses - len(self.turns)

    def view(self) -> AgentView:
        """What the agent may see now. Every view shares the game's agent RNG."""
        history = tuple(Step(t.guess, t.shown_row) for t in self.turns)
        return AgentView(self.belief, history, self.guesses_left, self.agent_rng)

    def step(self, guess: int, move_time_s: float = 0.0) -> Turn:
        """Play ``guess`` and return the turn record. Updates B after a wrong guess."""
        if self.over:
            raise RuntimeError("game is already over")
        if not 0 <= guess < self.matrix.shape[0]:
            raise ValueError(f"guess index out of range: {guess}")

        before = len(self.belief)
        if guess == self.answer:  # answer i is guess i
            self.won = True
            turn = Turn(guess, ALL_GREEN, ALL_GREEN, None, None, before, 1, move_time_s)
        else:
            true_row = int(self.matrix[guess, self.answer])
            lie = self.liar.choose_lie(guess, true_row, self.belief)
            shown = true_row if lie is None else lie.row
            self.belief = self.belief.after(guess, shown)
            # Checked with `raise` rather than `assert` so it can't be disabled by -O.
            if self.answer not in self.belief:
                raise AnswerEliminatedError(
                    f"answer {self.answer} eliminated after guess {guess}, "
                    f"true row {true_row}, shown row {shown}"
                )
            turn = Turn(
                guess,
                true_row,
                shown,
                None if lie is None else lie.tile,
                None if lie is None else lie.colour,
                before,
                len(self.belief),
                move_time_s,
            )
        self.turns.append(turn)
        return turn

    def record(self, strategy: str) -> GameRecord:
        """The game so far as a ``GameRecord``, labelled with the strategy's name."""
        return GameRecord(
            strategy,
            self.mode,
            self.answer,
            self.seed,
            self.max_guesses,
            list(self.turns),
            self.won,
        )


# ``seed`` is the seed for the full run, so all strategies play against the same liar
# RNG for each answer
def game_rngs(seed: int, answer: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Independent (liar, agent) RNGs for one game, which each from the pair (seed, answer).
    The RNG for agent must be different than the liar's so the agent strategy
    (if it uses random numbers) does not consume the random numbers the liar needs."""
    liar_ss, agent_ss = np.random.SeedSequence([seed, answer]).spawn(2)
    return np.random.default_rng(liar_ss), np.random.default_rng(agent_ss)


def play_game(
    strategy: Strategy,
    matrix: np.ndarray,
    answer: int,
    mode: str,
    seed: int,
    max_guesses: int | None = None,
) -> GameRecord:
    """Play one full game and return its record. Each move is timed."""
    game = Game(matrix, answer, mode, seed, max_guesses)
    while not game.over:
        view = game.view()
        t0 = time.perf_counter()
        guess = int(strategy.choose(view))
        game.step(guess, time.perf_counter() - t0)
    return game.record(strategy.name)

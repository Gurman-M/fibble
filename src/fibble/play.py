"""Interactive demo: a human plays the guesser (with agent hints) or the liar.

``fibble play``: the computer picks a secret answer and lies as usual. The
human types guesses and can ask for a hint at any point.

``fibble liar``: the human picks the secret answer and, on every row, chooses
which tile to lie about. The agent searches for the answer. The program shows
the human the true feedback and accepts only lies that change exactly one tile,
so the game stays within Fibble's rules and the true answer is never ruled out.

Both games end with the annotated trace: true rows, lies, and when each lie was
caught. Input and output go through ``ask`` and ``say`` functions, so tests can
script a whole game.
"""

from __future__ import annotations

import re
import secrets
import time
from collections.abc import Callable

import numpy as np

from fibble.belief import Belief
from fibble.env import MAX_GUESSES, Game, GameRecord
from fibble.patterns import GREEN, GREY, NUM_TILES, YELLOW, Lie, decode, lies, parse, render
from fibble.scoring import expected_size, guess_stats, information_gain, top_k, worst_case_size
from fibble.strategies import Strategy, make_strategy
from fibble.traces import format_annotated
from fibble.words import WordLists

Ask = Callable[[str], str]
Say = Callable[[str], None]

DESCRIPTIONS = {
    "s1": "S1 (random candidate)",
    "s2": "S2 (max information)",
    "s3": "S3 (expected size)",
    "s4": "S4 (beam expectimax)",
    "s5": "S5 (minimax)",
}
COLOUR_NAMES = {GREY: "grey", YELLOW: "yellow", GREEN: "green"}
COLOUR_KEYS = {GREY: "b", YELLOW: "y", GREEN: "g"}  # what to type; b for grey, as in parse()
_COLOUR_WORDS: dict[str, int] = {
    word: colour
    for names, colour in (
        (("b", "x", "0", "grey", "gray", "black", "white", "w"), GREY),
        (("y", "1", "yellow"), YELLOW),
        (("g", "2", "green"), GREEN),
    )
    for word in names
}
_LIE_TEXT = re.compile(r"^(?:tile\s*)?([1-9])\s*(?:->|>|:|=|to)?\s*([a-z0-9]+)$")
SHOW_CANDIDATES = 12
"""List the remaining candidates when there are at most this many."""


class Quit(Exception):
    """The player typed 'quit' or closed the input."""


def _ask(ask: Ask, prompt: str) -> str:
    try:
        text = ask(prompt).strip()
    except EOFError:
        raise Quit from None
    if text.lower() in ("q", "quit", "exit"):
        raise Quit
    return text


def describe(strategy: Strategy) -> str:
    """The strategy's report-friendly name, e.g. "S4 (beam expectimax)"."""
    base = strategy.name.split("-")[0]
    return DESCRIPTIONS.get(base, strategy.name)


def candidates_line(belief: Belief, words: WordLists, limit: int = SHOW_CANDIDATES) -> str:
    """How many candidates are left, listing them when there are at most ``limit``."""
    n = len(belief)
    if n > limit:
        return f"{n} candidates left"
    names = ", ".join(words.answers[i].upper() for i in belief.candidates)
    return f"{n} candidate{'s' if n != 1 else ''} left: {names}"


# ---------------------------------------------------------------------------
# Human guesser, with hints
# ---------------------------------------------------------------------------


def hint_lines(strategy: Strategy, game: Game, words: WordLists, top: int = 5) -> list[str]:
    """The strategy's pick, plus the best guesses by information, with what each leaves."""
    view = game.view()
    t0 = time.perf_counter()
    pick = int(strategy.choose(view))
    seconds = time.perf_counter() - t0
    stats = guess_stats(view.belief)
    info, exp, worst = information_gain(stats), expected_size(stats), worst_case_size(stats)
    shown = [pick] + [int(g) for g in top_k(info, stats.in_b, top, maximize=True) if g != pick]
    lines = [
        f"{describe(strategy)} suggests {words.guesses[pick].upper()} ({seconds:.1f}s)",
        "  guess   bits   avg left  worst left",
    ]
    for g in shown[:top]:
        mark = "  could win" if stats.in_b[g] else ""
        lines.append(
            f"  {words.guesses[g].upper()}  {info[g]:5.2f}  {exp[g]:8.1f}  {worst[g]:10d}{mark}"
        )
    lines.append("  (bits: information about the answer; left: candidates after the next row)")
    if round(info[pick], 9) < round(info.max(), 9):
        who = describe(strategy).split(" ")[0]
        lines.append(
            f"  ({who} ranks guesses by its own score, so its pick need not have the most bits)"
        )
    return lines


_GUESSER_HELP = """Type a 5-letter word to guess it. Other commands:
  hint   ask the agent for a suggestion
  left   show how many answers are still possible (and list them when few)
  quit   give up and see the answer"""


def play_guesser(
    matrix: np.ndarray,
    words: WordLists,
    mode: str = "random",
    *,
    answer: str | None = None,
    seed: int | None = None,
    hints: str = "s4",
    max_guesses: int | None = None,
    ask: Ask = input,
    say: Say = print,
) -> GameRecord:
    """A human guesses; the game lies as ``mode`` says. Returns the game record."""
    seed = secrets.randbelow(10**6) if seed is None else seed
    if answer is None:
        idx = int(np.random.default_rng(seed).integers(words.num_answers))
    else:
        if answer.lower() not in words.answers:
            raise ValueError(f"{answer!r} is not in the answer list")
        idx = words.index_of(answer)
    game = Game(matrix, idx, mode, seed, max_guesses)
    hint_strategy: Strategy | None = None

    rules = {
        "wordle": "honest feedback",
        "random": "one tile of every row is a lie (chosen at random)",
        "adversarial": "one tile of every row is a lie (chosen to keep you guessing)",
    }[mode]
    say(f"Fibble demo: {mode} mode, {game.max_guesses} guesses, {rules}. Seed {seed}.")
    say(_GUESSER_HELP)
    try:
        while not game.over:
            text = _ask(ask, f"\nGuess {len(game.turns) + 1}/{game.max_guesses}: ").lower()
            if not text:
                continue
            if text in ("help", "?"):
                say(_GUESSER_HELP)
                continue
            if text in ("left", "cands", "candidates"):
                say(candidates_line(game.belief, words))
                continue
            if text == "hint":
                if hint_strategy is None:
                    hint_strategy = make_strategy(hints, matrix)
                for line in hint_lines(hint_strategy, game, words):
                    say(line)
                continue
            if len(text) != NUM_TILES or not words.is_valid_guess(text):
                say(f"{text.upper()!r} is not a valid guess. (Type 'help' for commands.)")
                continue
            turn = game.step(words.index_of(text))
            if game.won:
                say(f"{text.upper()}  {render(turn.shown_row)}  solved!")
            else:
                say(
                    f"{text.upper()}  {render(turn.shown_row)}  {candidates_line(game.belief, words)}"
                )
    except Quit:
        say("Quitting.")

    record = game.record("human")
    reveal = f"The answer was {words.answers[idx].upper()}."
    if record.won:
        reveal = f"You won in {record.num_guesses}! {reveal}"
    elif game.over:
        reveal = f"Out of guesses. {reveal}"
    say(f"\n{reveal}")
    say(format_annotated(record, words, matrix))
    return record


# ---------------------------------------------------------------------------
# Human liar
# ---------------------------------------------------------------------------


def parse_lie(text: str, true_row: int) -> Lie:
    """Read a lie typed as "3y", "3 yellow", "tile 3 -> grey" or a full row like "bbgyb".

    Raises ValueError with a message for the player if it is not a valid lie:
    exactly one tile must change, to a different colour.
    """
    options = lies(true_row)
    t = " ".join(text.lower().split())
    m = _LIE_TEXT.match(t)
    if m is not None:
        tile = int(m[1]) - 1
        if not 0 <= tile < NUM_TILES:
            raise ValueError(f"tiles are numbered 1 to {NUM_TILES}")
        if m[2] not in _COLOUR_WORDS:
            raise ValueError(f"unknown colour {m[2]!r}: use grey, yellow or green")
        colour = _COLOUR_WORDS[m[2]]
        current = decode(true_row)[tile]
        if colour == current:
            raise ValueError(
                f"tile {tile + 1} is already {COLOUR_NAMES[colour]}: pick another colour"
            )
        return next(o for o in options if o.tile == tile and o.colour == colour)
    try:
        row = parse(t)
    except ValueError:
        raise ValueError(
            f"can't read {text!r}: try '3y', '3 yellow' or a row like 'bbgyb'"
        ) from None
    for o in options:
        if o.row == row:
            return o
    if row == true_row:
        raise ValueError("that is the true row: Fibble must lie about exactly one tile")
    raise ValueError("that row changes more than one tile: change exactly one")


class HumanLiar:
    """A liar that asks the player which lie to show (plugs into ``Game.liar``)."""

    def __init__(self, words: WordLists, ask: Ask, say: Say):
        self.words, self.ask, self.say = words, ask, say

    def choose_lie(self, guess: int, true_row: int, belief: Belief) -> Lie:
        """Show the true row, then ask until the player types a valid lie (or "auto")."""
        options = lies(true_row)
        sizes = [len(belief.after(guess, o.row)) for o in options]
        adversarial = int(np.argmax(sizes))  # first of the largest, like AdversarialLiar
        self.say(f"True feedback: {render(true_row)}")
        while True:
            text = _ask(
                self.ask, "Your lie (3y = tile 3 yellow, 5b = tile 5 grey, ? = list, auto): "
            )
            if text in ("?", "options", "list"):
                for i, (o, n) in enumerate(zip(options, sizes, strict=True)):
                    mark = "  <- adversarial pick" if i == adversarial else ""
                    self.say(
                        f"  {o.tile + 1}{COLOUR_KEYS[o.colour]}: tile {o.tile + 1} -> "
                        f"{COLOUR_NAMES[o.colour]:<6} shows {render(o.row)}  leaves {n}{mark}"
                    )
                continue
            if text.lower() in ("auto", "a"):
                return options[adversarial]
            try:
                return parse_lie(text, true_row)
            except ValueError as e:
                self.say(f"Not allowed: {e}")


def play_liar(
    matrix: np.ndarray,
    words: WordLists,
    strategy: str = "s4",
    *,
    answer: str | None = None,
    strategy_kwargs: dict | None = None,
    ask: Ask = input,
    say: Say = print,
) -> GameRecord:
    """The human picks the answer and lies; the agent guesses. Returns the game record.

    Raises ``Quit`` if the player quits before picking an answer (there is no
    game to show yet).
    """
    agent = make_strategy(strategy, matrix, **(strategy_kwargs or {}))
    say(f"You are the liar. {describe(agent)} has {MAX_GUESSES['random']} guesses.")
    while answer is None or answer.lower() not in words.answers:
        if answer is not None:
            say(f"{answer.upper()!r} is not in the answer list.")
        answer = _ask(ask, "Pick a secret answer (any word from the answer list): ")
    idx = words.index_of(answer)
    game = Game(matrix, idx, "random", seed=0)
    game.liar = HumanLiar(words, ask, say)  # the documented way to swap in another liar
    say("On every row, change exactly one tile of the true feedback.")

    try:
        while not game.over:
            t0 = time.perf_counter()
            guess = int(agent.choose(game.view()))
            seconds = time.perf_counter() - t0
            word = words.guesses[guess].upper()
            say(f"\nGuess {len(game.turns) + 1}: {word}  ({seconds:.1f}s)")
            turn = game.step(guess, seconds)
            if game.won:
                say(f"{word}  {render(turn.shown_row)}  the agent found it!")
            else:
                say(f"Shown: {render(turn.shown_row)}  {candidates_line(game.belief, words)}")
    except Quit:
        say("Quitting.")

    record = game.record(agent.name)
    record.env = "human liar"
    if record.won:
        say(f"\nThe agent found {answer.upper()} in {record.num_guesses} guesses.")
    elif game.over:
        say(f"\nYou win: the agent ran out of guesses. The answer was {answer.upper()}.")
    say(format_annotated(record, words, matrix))
    return record

"""Honest Wordle feedback and its integer encoding.

A feedback row is five colours: GREY = 0, YELLOW = 1, GREEN = 2. It is stored as
a base-3 integer from 0 to 242, with tile 1 as the most significant digit, so
all-grey is 0 and all-green (22222) is 242.

``pat()`` is the readable reference implementation. The vectorized version that
builds the whole pattern matrix is in ``fibble.matrix``, and the tests check the
two against each other.
"""

from __future__ import annotations

from collections import Counter
from typing import NamedTuple

import numpy as np

GREY, YELLOW, GREEN = 0, 1, 2
NUM_TILES = 5
NUM_PATTERNS = 3**NUM_TILES  # 243
ALL_GREY = 0
ALL_GREEN = NUM_PATTERNS - 1  # 242

Colours = tuple[int, int, int, int, int]

_EMOJI = {GREY: "⬜", YELLOW: "🟨", GREEN: "🟩"}
# Characters accepted by parse(): this includes emojis, plus letters for typing in a terminal.
_PARSE = (
    dict.fromkeys("⬜⬛bx-.0", GREY) | dict.fromkeys("🟨y1", YELLOW) | dict.fromkeys("🟩g2", GREEN)
)


def feedback(guess: str, answer: str) -> Colours:
    """Honest Wordle colours for ``guess`` against ``answer``.

    Duplicate letters follow the standard rule. Greens are assigned first. Each
    answer letter that wasn't matched by a green can then turn at most one guess
    letter yellow, working left to right. Every other tile is grey.
    """
    if len(guess) != NUM_TILES or len(answer) != NUM_TILES:
        raise ValueError(f"words must have {NUM_TILES} letters: {guess!r}, {answer!r}")

    colours = [GREY] * NUM_TILES
    unmatched: Counter[str] = Counter()
    for i, (g, a) in enumerate(zip(guess, answer)):
        if g == a:
            colours[i] = GREEN
        else:
            unmatched[a] += 1

    # We handle "yellow" letters from left to right
    for i, g in enumerate(guess):
        if colours[i] != GREEN and unmatched[g] > 0:
            colours[i] = YELLOW
            unmatched[g] -= 1

    return tuple(colours)  # type: ignore[return-value]


def encode(colours: tuple[int, ...] | list[int]) -> int:
    """Encode five colours as an integer 0–242, with tile 1 most significant."""
    if len(colours) != NUM_TILES:
        raise ValueError(f"expected {NUM_TILES} colours, got {len(colours)}")
    code = 0
    for c in colours:
        if c not in (GREY, YELLOW, GREEN):
            raise ValueError(f"invalid colour {c!r}")
        code = code * 3 + c
    return code


def decode(code: int) -> Colours:
    """Inverse of ``encode``."""
    if not 0 <= code < NUM_PATTERNS:
        raise ValueError(f"pattern code out of range: {code}")
    digits = []
    for _ in range(NUM_TILES):
        code, d = divmod(code, 3)  # gets the rightmost digit first
        digits.append(d)
    return tuple(reversed(digits))  # type: ignore[return-value]


def pat(guess: str, answer: str) -> int:
    """Honest feedback for ``guess`` against ``answer``, encoded as 0–242."""
    return encode(feedback(guess, answer))


def render(code: int) -> str:
    """Show a pattern code as emoji, e.g. 242 -> '🟩🟩🟩🟩🟩'."""
    return "".join(_EMOJI[c] for c in decode(code))


def parse(text: str) -> int:
    """Read a feedback row typed as emoji or letters, e.g. 'bbyby' or '⬜⬜🟨⬜🟨'.

    Accepted: g/2/🟩 for green, y/1/🟨 for yellow, b/x/-/./0/⬜/⬛ for grey.
    Case and spaces are ignored.
    """
    chars = [ch for ch in text.lower() if not ch.isspace()]
    try:
        return encode([_PARSE[ch] for ch in chars])
    except KeyError as e:
        raise ValueError(f"unrecognised feedback character {e.args[0]!r} in {text!r}") from None


# ---------------------------------------------------------------------------
# Lies: Fibble changes exactly one tile of the true row to a different colour.
# ---------------------------------------------------------------------------

LIES_PER_ROW = NUM_TILES * 2  # 5 tiles x 2 wrong colours = 10


class Lie(NamedTuple):
    """One possible lie: the ``tile`` (0-based) has been changed to ``colour``, resulting in ``row``."""

    tile: int
    colour: int
    row: int


def lies(true_row: int) -> tuple[Lie, ...]:
    """All 10 rows the liar can show for ``true_row``, in a fixed order.

    The order is tile 0 to 4, then the two wrong colours in ascending order. The
    adversarial liar breaks ties by taking the first lie in this order, which
    keeps it deterministic.
    """
    colours = list(decode(true_row))
    out = []
    for tile in range(NUM_TILES):
        for colour in (GREY, YELLOW, GREEN):
            if colour != colours[tile]:
                shown_row = colours.copy()
                shown_row[tile] = colour  # create the lie row
                out.append(Lie(tile, colour, encode(shown_row)))
    return tuple(out)


def _hamming_table() -> np.ndarray:
    # (243, 5) array that stores the colour for each tile of a pattern code c
    digits = np.array([decode(c) for c in range(NUM_PATTERNS)], dtype=np.uint8)
    # Cell [r, s, k] = True if rows r and s have different colours at tile k
    # The final result is (243, 243): the number of different tiles for each pair
    return (digits[:, None, :] != digits[None, :, :]).sum(axis=2).astype(np.uint8)


# HAMMING[r, s] is the number of tiles where rows r and s differ (0-5). Fibble keeps
# answer a after seeing row o only if HAMMING[pat(g, a), o] == 1.
HAMMING: np.ndarray = _hamming_table()
# Prevent the table from being overwritten elsewhere
HAMMING.flags.writeable = False

# ONE_LIE[t, o] = P(shown row o | true row t) under the random liar: 1/10 if o is
# one of the 10 possible lie rows of t, else 0. Each row sums to 1.
ONE_LIE: np.ndarray = (HAMMING == 1).astype(np.float64) / LIES_PER_ROW
ONE_LIE.flags.writeable = False

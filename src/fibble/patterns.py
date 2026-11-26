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

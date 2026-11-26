"""The belief state B: the answers that are still possible.

The prior is uniform, so B is just a set of answer indices and every member has
probability 1/|B|.

Filter rule after guessing g and seeing row o:

* **Fibble** (``lying=True``): keep answer a only if ``pat(g, a)`` differs from o
  in exactly one tile. An exact match is removed, because Fibble always lies.
* **Wordle** (``lying=False``): keep a only if ``pat(g, a) == o``.

In both modes the guess itself is removed after a wrong guess. Wordle's filter
does this automatically, but in Fibble a row with four greens is one tile away
from all-green, so without this step g would survive its own failed guess.

The game loop, not the Belief, checks that the true answer survives each update,
because the Belief doesn't know the answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fibble.patterns import HAMMING


@dataclass(frozen=True, eq=False)
class Belief:
    """An immutable set of candidate answers. ``after()`` returns a new Belief.

    Being immutable lets lookahead strategies branch on hypothetical rows
    without copying or undoing anything. By taking a Belief ``b`` and doing
    ``b.after()`` many times, it can see hypothetical Belief states without
    changing ``b`` itself.
    """

    matrix: np.ndarray = field(repr=False)
    """Pattern matrix, (num_guesses, num_answers). Guess i == answer i for i < num_answers."""
    candidates: np.ndarray
    """Answer indices still possible: 1-D, strictly increasing, read-only once stored."""
    lying: bool
    """True for Fibble (exactly one lie per row), False for Wordle."""

    def __post_init__(self) -> None:
        c = self.candidates
        if c.ndim != 1:
            raise ValueError(f"candidates must be 1-D, got shape {c.shape}")
        # __contains__ uses binary search, so the order must be checked here.
        # This costs a few microseconds for 2,315 entries.
        if len(c) > 1 and not (c[1:] > c[:-1]).all():
            raise ValueError("candidates must be strictly increasing (sorted, no duplicates)")
        c.flags.writeable = False

    @classmethod
    def initial(cls, matrix: np.ndarray, lying: bool) -> Belief:
        """Before any guess, B contains every possible answer.
        All strategies start from this Belief state and slowly
        their own Belief state by removing candidate answers."""
        return cls(matrix, np.arange(matrix.shape[1]), lying)

    def __len__(self) -> int:
        return len(self.candidates)

    def __contains__(self, answer: int) -> bool:
        """Check if B still contains the answer. If answer is in the array, i is the index."""
        i = np.searchsorted(self.candidates, answer)
        return bool(i < len(self.candidates) and self.candidates[i] == answer)

    def consistent_with(self, guess: int, row: int) -> np.ndarray:
        """Boolean mask over ``candidates``: which ones survive seeing ``row`` for ``guess``."""
        # 1D-array of the true pattern for each remaining candidate on the guess
        true_rows = self.matrix[guess, self.candidates]
        if self.lying:
            keep = HAMMING[row][true_rows] == 1
        else:
            keep = true_rows == row
        # Answer i is guess i, so this drops the guessed word itself
        # This line does nothing if a guess is not a possible answer
        keep &= self.candidates != guess
        # Returns an array of bools the same size as candidates
        return keep

    def after(self, guess: int, row: int) -> Belief:
        """B after guessing ``guess`` and seeing ``row``, where the guess was wrong.
        Only the values of candidate indices that are True in consistent_with() are kept."""
        return Belief(self.matrix, self.candidates[self.consistent_with(guess, row)], self.lying)

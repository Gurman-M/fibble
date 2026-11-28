"""S2: max-information (greedy)."""

from __future__ import annotations

import numpy as np

from fibble.scoring import GuessStats, information_gain
from fibble.strategies.greedy import GreedyStrategy


class MaxEntropy(GreedyStrategy):
    """Pick the guess with the most expected information about the answer.

    The score is the mutual information I(answer; shown row | g) under the
    one-lie observation model, over the 243 rows plus the win outcome. It
    searches all 12,972 guesses.

    The class is still called "max-entropy" because in Wordle I equals the
    entropy H(row | g) of the next row. In Fibble, H also counts the liar's
    random choice of tile: log2(10) bits per wrong candidate that say nothing
    about the answer. That favours guesses that can't win by log2(10)/|B| bits.
    Scoring with I removes that bias, which mattered in practice: on the first
    600 answers (seed 0), against the random liar, mean guesses went from 4.80
    with H to 4.45 with I.
    """

    name = "s2"
    maximize = True

    def score(self, stats: GuessStats) -> np.ndarray:
        return information_gain(stats)

"""S3: expected-size (greedy)."""

from __future__ import annotations

import numpy as np

from fibble.scoring import GuessStats, expected_size
from fibble.strategies.greedy import GreedyStrategy


class ExpectedSize(GreedyStrategy):
    """Pick the guess that minimizes E[|B'|], the expected number of candidates
    left after the next row.

    The scoring is pure counting: Σ_o P(o|g)·|B'(o)|, where a win leaves 0
    candidates. Searches all 12,972 guesses.
    """

    name = "s3"
    maximize = False

    def score(self, stats: GuessStats) -> np.ndarray:
        return expected_size(stats)

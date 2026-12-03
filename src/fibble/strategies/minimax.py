"""S5: minimax with pruning."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fibble.patterns import HAMMING, LIES_PER_ROW
from fibble.scoring import pattern_histogram
from fibble.strategies.greedy import GreedyStrategy

if TYPE_CHECKING:
    from fibble.belief import Belief
    from fibble.env import AgentView

_ONE_TILE = (HAMMING == 1).astype(np.float32)
DEFAULT_CHUNK = 256


class Minimax(GreedyStrategy):
    """Minimize the worst case: the largest B' over every answer in B and every lie.

    For guess g, worst(g) = max over shown rows o of |B'(o)|. In Fibble every
    row a liar could show counts. An adversarial liar can always pick the worst
    one, so S5 plays as if it will. A win (g in B) is the best outcome and never
    the worst. The minimax score breaks ties by the expected size under the
    random-liar model:

        score(g) = worst(g) + E[|B'|](g) / (|B| + 1)

    E[|B'|] is always below |B| + 1, so the second term is below 1, and the
    whole-number worst case still decides first. Remaining ties go to guesses in
    B, then to the lowest guess index.

    Pruning (branch and bound, like α-β cutoffs): a cheap lower bound on
    worst(g) comes from the true-row histogram alone, with no 243x243 product.
    Every lie of the largest true-row group keeps that whole group, so
    worst(g) >= max_t hist[g, t]. In Wordle this bound is exact.

    A pigeonhole bound, ceil(10·m / min(243, 10·#groups)) with m = |B| - [g in B],
    was tried and dropped. It was never larger than the histogram bound, in 343
    positions from real games. With 24 groups or fewer it is ceil(m / #groups),
    and the largest group is at least that big. With more groups it is about
    m / 24.3, and the largest group was always bigger.

    Guesses are scored exactly in order of increasing bound, ``chunk`` at a
    time. The search stops as soon as the next bound is above the best worst
    case found so far: no remaining guess can beat it or tie it. The result is
    the same as scoring every guess (``prune=False``); a test checks this.
    ``last_scored`` records how many guesses the last search scored exactly.
    """

    name = "s5"
    maximize = False

    def __init__(
        self,
        matrix: np.ndarray,
        *,
        prune: bool = True,
        chunk: int = DEFAULT_CHUNK,
        use_cache: bool = True,
    ):
        super().__init__(matrix, use_cache=use_cache)
        if chunk < 1:
            raise ValueError(f"chunk must be at least 1, got {chunk}")
        self.prune = prune
        self.chunk = chunk
        self.last_scored = 0
        self.scored_total = 0
        self.considered_total = 0

    def _compute(self, view: AgentView) -> int:
        return self.search(view.belief)

    @staticmethod
    def lower_bounds(hist: np.ndarray) -> np.ndarray:
        """A lower bound on worst(g) for every guess: the largest true-row group.

        Exact in Wordle.
        """
        return hist.max(axis=1).astype(np.int64)

    def search(self, b: Belief) -> int:
        hist = pattern_histogram(b.matrix, b.candidates)
        num_guesses = len(hist)
        in_b = np.zeros(num_guesses, dtype=bool)
        in_b[b.candidates] = True
        k = LIES_PER_ROW if b.lying else 1
        bound = self.lower_bounds(hist)

        order = (
            np.lexsort((np.arange(num_guesses), ~in_b, bound))
            if self.prune
            else np.arange(num_guesses)
        )
        best_worst = np.inf
        idx_parts, score_parts = [], []
        for start in range(0, num_guesses, self.chunk):
            idx = order[start : start + self.chunk]
            if self.prune and bound[idx[0]] > best_worst:
                break  # bounds are sorted: nothing left can reach the best worst case
            counts = self._counts(hist[idx], b.lying)
            worst = counts.max(axis=1)
            expected = (counts * counts).sum(axis=1) / (k * len(b))
            idx_parts.append(idx)
            score_parts.append(worst + expected / (len(b) + 1))
            best_worst = min(best_worst, float(worst.min()))

        idx = np.concatenate(idx_parts)
        scores = np.round(np.concatenate(score_parts), 9)
        self.last_scored = len(idx)
        self.scored_total += len(idx)
        self.considered_total += num_guesses
        # Position (in idx) of the best guess: lowest score, then in B, then lowest index.
        best = np.lexsort((idx, ~in_b[idx], scores))[0]
        return int(idx[best])

    @staticmethod
    def _counts(hist: np.ndarray, lying: bool) -> np.ndarray:
        """|B'| for each shown row, for these guesses (int64)."""
        if not lying:
            return hist.astype(np.int64)
        return (hist.astype(np.float32) @ _ONE_TILE).astype(np.int64)

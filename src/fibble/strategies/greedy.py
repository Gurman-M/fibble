"""Shared machinery for the one-step greedy strategies (S2, S3)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fibble.scoring import GuessStats, guess_stats, pick_best

if TYPE_CHECKING:
    from fibble.env import AgentView


class GreedyStrategy:
    """Score every guess with ``score()`` and play the best one.

    Choices are memoized by ``(mode, history)``. In a real game B depends only on
    the history and the mode, so the same history always gives the same guess.
    Every game starts from the same full B, so the opening is computed once.
    Second guesses repeat often too, because they depend only on the first shown
    row.

    The key leaves out B and the matrix, which has two consequences:

    * One strategy object serves one matrix. ``choose`` raises if a belief was
      built on a different matrix, instead of silently returning a stored guess
      for the wrong word lists.
    * A Belief built by hand (not from the history) can collide with a stored
      key, e.g. the empty history ``()``. Tests that do this should use a fresh
      object, or ``use_cache=False``.

    Timing: with the cache on, repeated moves cost almost nothing, so mean move
    times underestimate the real cost of computing a move, and they change with
    ``--workers`` (each worker computes the opening once). Measure move times
    with ``use_cache=False``.
    """

    name = "greedy"
    maximize = True

    def __init__(self, matrix: np.ndarray, *, use_cache: bool = True):
        self._matrix = matrix
        self.use_cache = use_cache
        self._cache: dict[tuple, int] = {}

    @property
    def matrix(self) -> np.ndarray:
        """The pattern matrix this strategy was built for."""
        return self._matrix

    def score(self, stats: GuessStats) -> np.ndarray:
        """One score per row of ``stats``; subclasses define it (S2, S3)."""
        raise NotImplementedError

    def _compute(self, view: AgentView) -> int:
        stats = guess_stats(view.belief)
        return pick_best(self.score(stats), stats.in_b, self.maximize)

    def choose(self, view: AgentView) -> int:
        b = view.belief
        if b.matrix is not self._matrix:
            raise ValueError(
                f"{self.name} was built for a different pattern matrix; "
                "make one strategy object per matrix"
            )
        if len(b) == 1:  # The only possible answer
            return int(b.candidates[0])
        if not self.use_cache:
            return self._compute(view)
        key = (b.lying, view.history)
        if key not in self._cache:
            self._cache[key] = self._compute(view)
        return self._cache[key]

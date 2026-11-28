"""S1: the random baseline."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from fibble.env import AgentView


class RandomPick:
    """Guess a uniformly random word from B.

    It uses the agent RNG in ``view``, which is seeded per game, so runs are
    reproducible. Answer index i is also guess index i, so a candidate can be
    returned as a guess directly.
    """

    name = "s1"

    def __init__(self, matrix: np.ndarray | None = None, *, use_cache: bool = True):
        # Needs no precomputation and has nothing to cache. It takes the same
        # arguments as every other strategy, so all of them are built the same way.
        pass

    def choose(self, view: AgentView) -> int:
        return int(view.rng.choice(view.belief.candidates))

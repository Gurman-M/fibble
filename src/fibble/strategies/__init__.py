"""Guess-selection strategies S1–S5, looked up by name."""

from __future__ import annotations

import numpy as np

from fibble.strategies.base import Strategy
from fibble.strategies.random_pick import RandomPick

# Add new strategy classes here. Each class's own ``name`` attribute is its
# registry key, so the CLI name and the name written to CSVs can't drift apart.
_CLASSES: tuple[type, ...] = (RandomPick,)

STRATEGIES: dict[str, type] = {cls.name: cls for cls in _CLASSES}


def make_strategy(name: str, matrix: np.ndarray, **kwargs) -> Strategy:
    """Build strategy ``name`` (e.g. 's1'). Keyword arguments go to its constructor."""
    try:
        cls = STRATEGIES[name]
    except KeyError:
        raise ValueError(f"unknown strategy {name!r}; expected one of {list(STRATEGIES)}") from None
    return cls(matrix, **kwargs)


__all__ = ["STRATEGIES", "Strategy", "make_strategy"]

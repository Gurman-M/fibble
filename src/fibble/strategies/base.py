"""The interface every guess-selection strategy implements."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from fibble.env import AgentView


class Strategy(Protocol):
    """A guess-selection strategy: picks the next guess from the agent's view."""

    name: str
    """Short id used in CSVs and traces, e.g. 's1'."""

    def choose(self, view: AgentView) -> int:
        """Return the guess index (0 to num_guesses-1) to play next."""
        ...

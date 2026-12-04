"""S4: depth-2 beam expectimax."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fibble import openings
from fibble.heuristic import Heuristic, heuristic_path
from fibble.scoring import GuessStats, guess_stats, information_gain, pick_best, top_k
from fibble.strategies.greedy import GreedyStrategy

if TYPE_CHECKING:
    from fibble.belief import Belief
    from fibble.env import AgentView

DEFAULT_K = 20
DEFAULT_POOL = 100
_FOLLOW_CACHE_MAX = 500_000


def pool_tag(pool: int | None) -> str:
    """Name suffix for a pool setting: '-p100', or '-exact' for the full search."""
    return "-exact" if pool is None else f"-p{pool}"


class BeamExpectimax(GreedyStrategy):
    """Two guesses of lookahead, scored by expected guesses to finish.

    For the current belief B:

    1. Beam: the top ``k`` guesses by S2's score (information gain).
    2. For each beam guess g, expectimax over the next row under the one-lie model:

           E(g) = 1 + Σ_o P(o | g) · E2(B'_o)        (a win adds nothing more)

    3. Follow-up: in each B'_o, S2 chooses the next guess g2, and the leaves
       are scored with h:

           E2(B') = 1 + Σ_o2 P(o2 | g2) · h(|B''_o2|)

    4. Play the beam guess with the smallest E(g). Ties go to guesses in B, then
       to the better ranking in S2.

    h is the fitted heuristic from ``fibble.heuristic``: one for Fibble and one
    for Wordle, picked by the belief's mode. Fibble always uses the random-liar
    model and its h, including against the adversarial liar, because that model
    is S4's view of the world.

    Exact shortcuts in E2: |B'| = 1 gives 1 (guess it to win). |B'| = 2 gives 1.5:
    S2 guesses a candidate, which wins half the time, and otherwise the last one
    wins on the next turn. Both candidates give the maximum 1 bit and the tie-break
    prefers whichever is in B. Values of E2 are memoized by B', because the same B'
    turns up under different beam guesses and in later games.

    Restricted follow-up search (``pool``): an exact follow-up runs S2 over all
    12,972 guesses for every B', which costs 15-140 s per move. With ``pool=M``
    (default 100), S2's follow-up search covers only the top M guesses for the
    current move plus B''s own candidates. The beam itself still comes from all
    guesses. On 12 real positions this changed E(pick) by 0.0012 guesses on
    average (0.008 at most) and was 78-96x faster (median 88x; see
    ``fibble pool-check``). ``pool=None`` is the exact
    version. The name records the setting: ``s4-p100`` or ``s4-exact``.

    Opening book: the first move is the same in every game of a mode, but at
    |B| = 2,315 it is the slowest move. A saved opening (see ``fibble.openings``)
    is used when one exists for the same mode, k, pool, h and word lists, and the
    cache is on. Timing runs (``use_cache=False``) always compute it.
    """

    name = "s4"

    def __init__(
        self,
        matrix: np.ndarray,
        *,
        k: int = DEFAULT_K,
        pool: int | None = DEFAULT_POOL,
        use_cache: bool = True,
        heuristics: Mapping[bool, Heuristic] | None = None,
        opening_book: Path | None = openings.OPENINGS_PATH,
    ):
        super().__init__(matrix, use_cache=use_cache)
        self.opening_book = opening_book  # None: always compute the opening
        if k < 1:
            raise ValueError(f"beam width k must be at least 1, got {k}")
        if pool is not None and pool < 0:
            raise ValueError(f"pool must be non-negative, got {pool}")
        self.k = k
        # The number of guesses we will do a full search on
        self.pool = pool
        # The CSV name records the options, so runs with different settings can't be mixed up.
        self.name = "s4" + ("" if k == DEFAULT_K else f"-k{k}") + pool_tag(pool)
        self._heuristics: dict[bool, Heuristic] = dict(heuristics or {})
        # The cache which maps B' -> E2(B'); the choice of S2 given B'
        self._follow_cache: dict[tuple[bool, bytes], float] = {}
        self._pool_guesses: np.ndarray | None = None  # set per move when pool is not None
        self.opening_book_hits = 0

    def heuristic(self, lying: bool) -> Heuristic:
        """Store a different h table depending on the mode being played (Wordle or Fibble)."""
        if lying not in self._heuristics:
            self._heuristics[lying] = Heuristic.load(heuristic_path(lying))
        return self._heuristics[lying]

    # The search

    def _compute(self, view: AgentView) -> int:
        if not self.use_cache:
            self._follow_cache.clear()  # when we want to measure the real move time
        elif not view.history:
            stored = openings.lookup(self, view.belief.lying)  # None if no valid saved opening
            if stored is not None:
                self.opening_book_hits += 1
                return stored
        return self.search(view.belief)

    def search(self, b: Belief) -> int:
        """Run the full depth-2 search for belief ``b`` (no opening book, no move cache)."""
        beam, values, stats = self.beam_values(b)
        # Lowest guess index first; then in B; then S2 rank (the beam order).
        order = np.lexsort((np.arange(len(beam)), ~stats.in_b[beam], np.round(values, 9)))
        return int(beam[order[0]])

    def beam_values(self, b: Belief) -> tuple[np.ndarray, np.ndarray, GuessStats]:
        """The beam for ``b`` (S2 order), E(g) for each beam guess, and the stats of ``b``."""
        stats = guess_stats(b)
        info = information_gain(stats)
        beam = top_k(info, stats.in_b, self.k, maximize=True)
        if self.pool is not None:
            # Follow-ups search the top `pool` guesses for this move (plus each B''s
            # own candidates), not all 12,972 guesses.
            self._pool_guesses = np.sort(top_k(info, stats.in_b, self.pool, maximize=True))
            # E(B') depends on B' and the pool list. We clear if pool is not None
            # because we do not want different pools with the same B' to have the
            # same number of expected guesses.
            self._follow_cache.clear()
        values = np.array([self.expected_guesses(b, stats, int(g)) for g in beam])
        return beam, values, stats

    def expected_guesses(self, b: Belief, stats: GuessStats, g: int) -> float:
        """E(g): expected guesses to finish if ``g`` is played now (``stats`` is for ``b``)."""
        row = stats.counts[
            g
        ]  # (num_guesses, 243): the number of candidates remaining for a row o shown for guess g
        value = 1.0  # the guess g itself
        for o in np.flatnonzero(row):
            value += row[o] / stats.total * self.follow_up(b.after(g, int(o)))
        return value

    def follow_up(self, b: Belief) -> float:
        """E2(B'): expected guesses to finish from B' when S2 picks the next guess."""
        n = len(b)
        if n == 1:
            return 1.0
        if n == 2:
            return 1.5
        # Convert to bytes because array cannot be key
        key = (b.lying, b.candidates.astype(np.int16).tobytes())
        cached = self._follow_cache.get(key)
        if cached is not None:
            return cached
        value = self.follow_up_value(b)
        if len(self._follow_cache) >= _FOLLOW_CACHE_MAX:
            self._follow_cache.clear()
        self._follow_cache[key] = value
        return value

    def follow_up_choice(self, b: Belief) -> tuple[int, GuessStats, int]:
        """S2's follow-up guess given a B': (guess index, stats, its row in stats)."""
        if self.pool is None or self._pool_guesses is None:
            stats = guess_stats(b)  # score all guesses, since no pool
        else:
            stats = guess_stats(
                b, np.union1d(self._pool_guesses, b.candidates)
            )  # score only pool list and candidates
        # pos is the row position in stats.guesses that is the best (not always the guess index)
        pos = pick_best(information_gain(stats), stats.in_b, maximize=True)
        return stats.guess_index(pos), stats, pos

    def follow_up_value(self, b: Belief) -> float:
        """E2(B') computed in full: no shortcuts, no cache."""
        _, stats, pos = self.follow_up_choice(b)
        row = stats.counts[pos]  # the 243 counts for g2 in B'
        sizes = row[row > 0]
        return 1.0 + float((sizes / stats.total * self.heuristic(b.lying)(sizes)).sum())

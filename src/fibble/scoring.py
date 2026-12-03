"""Vectorized guess scoring shared by S2–S5.

For a belief B and all guesses g at once:

1. hist[g, t]: number of candidates a in B (a != g) whose true row is t.
   a == g is left out: guessing it is a win, not a feedback row.

2. counts[g, o]: number of candidates that stay in B if row o is shown,
   so counts[g, o] == len(B.after(g, o)).
   - Wordle: the true row must equal o, so counts = hist.
   - Fibble: the true row must be one tile from o, so counts[g, o] is the
     sum of hist[g, t] over the 10 rows t next to o. With A[t, o] = 1 for
     neighbours (else 0), this is counts = hist @ A.

Probabilities (random-liar model: each candidate 1/|B|, each lie 1/k):
- k = 10 lies per row in Fibble, 1 in Wordle.
- N = k·|B| is the number of equally likely (candidate, lie) pairs.
- P(row o | g) = counts[g, o] / N.
- P(win | g)   = 1/|B| if g is in B, else 0.
- For each g, the row probabilities plus P(win) sum to 1.

This is the random-liar observation model, with every lie equally likely. S2 and
S3 use it in all environments: it's their model of the world, not the
environment's actual rule.

Liar noise: ``entropy()`` is H(shown row | g). In Fibble, part of that entropy
comes from the liar's random choice of tile: each wrong candidate spreads over
its 10 lie rows, adding log2(10) bits that say nothing about the answer. A win
has no lie, so it adds no such noise. H therefore gives guesses outside B an
unfair extra log2(10)/|B| bits over guesses in B. ``information_gain()`` takes
the noise out:

    I(answer; row | g) = H(row | g) - H(row | answer, g)
                       = H(row | g) - (1 - P(win | g)) * log2(k)

In Wordle k = 1, so I == H. S2 scores with I.

Everything stays as whole-number counts until the final division, so equal
scores tie exactly and tie-breaking is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fibble.belief import Belief
from fibble.patterns import ALL_GREEN, HAMMING, LIES_PER_ROW, NUM_PATTERNS

# A[t, o] = 1 if o is one tile from t. It is stored as float32 so the matmul can
# use BLAS, which is about 100x faster than an integer matmul. The results are
# still exact: every count is at most |B| <= 2,315, far below 2**24, the largest
# whole number float32 holds exactly.
_ONE_TILE = (HAMMING == 1).astype(np.float32)
_ONE_TILE.flags.writeable = False
_CHUNK_CELLS = 4_000_000


def pattern_histogram(
    matrix: np.ndarray, candidates: np.ndarray, guesses: np.ndarray | None = None
) -> np.ndarray:
    """``hist[g, t]`` for every guess g: candidates a != g with ``pat(g, a) == t``.

    Returns a (num_guesses, 243) int32 array, or (len(guesses), 243) when
    ``guesses`` (sorted guess indices) restricts the rows. Each guess row sums
    to |B| - [g in B]. It uses one ``bincount`` per chunk of guesses rather
    than a Python loop.
    """
    if guesses is None:
        sub = matrix[:, candidates]  # (num_guesses, |B|) true rows of the candidates
    else:
        sub = matrix[np.ix_(guesses, candidates)]
    num_guesses = len(sub)
    hist = np.empty((num_guesses, NUM_PATTERNS), dtype=np.int32)
    # Size chunks by |B|, so each bincount handles about _CHUNK_CELLS (guess, answer)
    # pairs. A small B then needs only one or two chunks.
    chunk = max(1, _CHUNK_CELLS // max(1, len(candidates)))
    for start in range(0, num_guesses, chunk):
        block = sub[start : start + chunk].astype(np.intp)
        n = len(block)
        flat = (np.arange(n)[:, None] * NUM_PATTERNS + block).ravel()
        hist[start : start + n] = np.bincount(flat, minlength=n * NUM_PATTERNS).reshape(
            n, NUM_PATTERNS
        )
    # Guessing a candidate is a win, not an all-green row. Answer i is guess i.
    if guesses is None:
        hist[candidates, ALL_GREEN] -= 1
    else:
        hist[np.isin(guesses, candidates), ALL_GREEN] -= 1
    return hist


@dataclass(frozen=True)
class GuessStats:
    """Outcome counts for every guess (or for a subset of guesses), for one belief.

    Row i of every array is guess i, or ``guesses[i]`` when the stats were built
    for a subset. Use ``guess_index(i)`` to turn a row position into a guess index.
    """

    counts: np.ndarray
    """(rows, 243) int32: |B'| after each shown row."""
    in_b: np.ndarray
    """(rows,) bool: True/False whether guessing g can win right now."""
    size: int
    """|B|."""
    lies_per_row: int
    """k: 10 in Fibble, 1 in Wordle. Each candidate puts k units into ``counts``."""
    guesses: np.ndarray | None = None
    """Sorted guess indices of the rows, or None for all guesses."""

    def guess_index(self, row: int) -> int:
        """The guess index (into the full guess list) of row ``row``."""
        return int(row if self.guesses is None else self.guesses[row])

    @property
    def total(self) -> int:
        """N = k·|B|, the denominator for row probabilities."""
        return self.lies_per_row * self.size

    def row_probs(self) -> np.ndarray:
        """P(shown row o | g), shape (num_guesses, 243)."""
        return self.counts / self.total

    def win_probs(self) -> np.ndarray:
        """P(win | g), shape (num_guesses,)."""
        return self.in_b / self.size


def guess_stats(belief: Belief, guesses: np.ndarray | None = None) -> GuessStats:
    """Outcome counts for all guesses, or only for ``guesses`` (sorted, unique indices).

    Restricting to a sorted subset keeps the tie-breaks of ``top_k`` and
    ``pick_best`` the same, because row order is still guess-index order.
    Convert their results with ``stats.guess_index``.
    """
    if guesses is not None and len(guesses) > 1 and not (np.diff(guesses) > 0).all():
        raise ValueError("guesses must be sorted and unique")
    hist = pattern_histogram(belief.matrix, belief.candidates, guesses)
    if belief.lying:
        counts = (hist.astype(np.float32) @ _ONE_TILE).astype(np.int32)
        k = LIES_PER_ROW
    else:
        counts = hist
        k = 1
    if guesses is None:
        in_b = np.zeros(belief.matrix.shape[0], dtype=bool)
        # Boolean mask that makes every guess i that matches some answer i in B as True
        in_b[belief.candidates] = True
    else:
        in_b = np.isin(guesses, belief.candidates)
    return GuessStats(counts, in_b, len(belief), k, guesses)


def _xlog2x(x: np.ndarray) -> np.ndarray:
    """x·log2(x) for counts x >= 0, with 0·log2(0) = 0.

    log2(max(x, 1)) is 0 at both x = 0 and x = 1, so no masking is needed.
    """
    x = np.asarray(x, dtype=np.float64)
    return x * np.log2(np.maximum(x, 1.0))


def entropy(stats: GuessStats) -> np.ndarray:
    """Expected information H(o | g) in bits for every guess, including the win outcome.

    For a row with count C, the probability is p = C / N. Put this into one term of the sum.

    −p · log2(p) = −(C/N) · log2(C/N)
                = −(C/N) · (log2 C − log2 N)
                = (C/N) · log2 N  −  (C · log2 C) / N

    Add this over all 243 rows. log2 N and N are the same for all rows, so they move outside the sum:

    H_rows = ( log2(N) · ΣC  −  Σ C·log2(C) ) / N

    The log only ever sees whole-number counts that lie between 0 and |B|, so C·log2(C)
    comes from a small lookup table: about 3x faster than calling log2 on all
    3 million cells, with identical results.
    """
    c, n = stats.counts, stats.total
    # table[c].sum(axis=1) is Σ C·log2(C), for each guess
    table = _xlog2x(np.arange(stats.size + 1))
    # H_rows = ( log2(N) · ΣC  −  Σ C·log2(C) ) / N
    rows = (np.log2(n) * c.sum(axis=1, dtype=np.int64) - table[c].sum(axis=1)) / n
    p_win = stats.win_probs()  # 1/|B| if g is in B, else 0
    win = np.zeros_like(p_win)
    pos = p_win > 0
    win[pos] = -p_win[pos] * np.log2(p_win[pos])
    return rows + win


def information_gain(stats: GuessStats) -> np.ndarray:
    """Mutual information I(answer; shown row | g) in bits, for every guess.

    I = H(row | g) - H(row | answer, g). Given the answer, a wrong guess's row is
    uniform over its k lies (k = 10 in Fibble), contributing log2(k) bits.
    A win is certain and contributes 0. So:

        I = H - (1 - P(win | g)) * log2(k)

    This is the information a guess gives about the answer, with the liar's coin
    flips removed. In Wordle k = 1, so I equals ``entropy()`` exactly. See the
    module docstring for why this matters.
    """
    h = entropy(stats)
    if stats.lies_per_row == 1:
        return h
    return h - (1.0 - stats.win_probs()) * np.log2(stats.lies_per_row)


def expected_size(stats: GuessStats) -> np.ndarray:
    """E[|B'|] (average size of B) after the next row for every guess
    over all (243) patterns: Σ_o P(o|g)·|B'(o)| = Σ (C / N) · C = ΣC²/N.

    - P(o | g) = C / N
    - |B'(o)| = C (because counts[g, o] == len(B.after(g, o)))

    A win counts as size 0, because the game is over.
    """
    c = stats.counts.astype(np.int64)  # int64 so the squares can't overflow
    # A 1D array of E[|B'|] for every possible guess
    return (c * c).sum(axis=1) / stats.total


def worst_case_size(stats: GuessStats) -> np.ndarray:
    """Finds the max |B'(o)| over all 243 rows o for each guess.
    The feedback row which would leave the most answers in B'.
    The AdversarialLiar picks the worst lie among these feedback rows.

    Many guesses share the same worst case, because it ignores probabilities.
    S5 (``strategies/minimax.py``) breaks those ties by expected size before the
    index tie-break: ``worst + expected / (|B| + 1)``. Since expected < |B| + 1,
    the worst case still decides first. S5 computes this itself, chunk by chunk,
    so it can prune; this function is the all-guesses reference its tests use."""
    return stats.counts.max(axis=1).astype(np.int64)


_TIE_DECIMALS = 9


def top_k(scores: np.ndarray, in_b: np.ndarray, k: int, maximize: bool) -> np.ndarray:
    """The ``k`` best guess indices, best first, with a fixed tie-break.

    Scores are rounded to 9 decimals first, so guesses with the same outcome
    counts in a different column order tie exactly instead of being ordered by
    floating-point noise (about 1e-15). Ties go first to guesses in B (they
    might win), then to the lowest guess index. Answers come first in the guess
    list, so that favours answer words. S4 uses this for its beam.
    """
    s = np.round(scores if maximize else -scores, _TIE_DECIMALS)
    # lexsort sorts by its last key first: score (best first), then in B, then index.
    order = np.lexsort((np.arange(len(s)), ~in_b, -s))
    return order[:k]


def pick_best(scores: np.ndarray, in_b: np.ndarray, maximize: bool) -> int:
    """The single best guess index, with the same tie-break as ``top_k``."""
    return int(top_k(scores, in_b, 1, maximize)[0])

"""The leaf heuristic h(|B|) for S4: the expected number of guesses still needed,
counting the winning guess, when a turn starts with |B| candidates.

It is fitted from S2 games, measured as S2 actually plays. Against the random
liar, the fitting games use seeds 100-104 (``FIT_SEEDS``), which are kept apart
from the evaluation seeds 0-4. Wordle has no randomness, so its fit uses the
same games S2 plays in evaluation. h is an average over all games that reach a
given |B|, not a lookup of individual games, so this is mild, but it is noted in
the saved metadata.

Fitting:

1. Every turn of every game gives one sample (n, r): n = |B| at the start of
   the turn, r = guesses from this turn to the win, inclusive. A lost game
   gives r = guesses left + 1, a lower bound, and the number of losses is saved.
2. Samples are grouped by n: exact values up to 15 (where n is small), then bins that grow by a
   factor of 1.25 (17–21, 22–27, 28–34, and so on).

   A group with fewer than ``MIN_SAMPLES`` samples gives an unreliable average. Such a group is
   joined to its neighbour until it has at least ``MIN_SAMPLES`` samples.
3. A larger B must never look easier than a smaller B. But random variation can give, for example,
   an average of 2.6 for n = 9 and 2.4 for n = 10. If S4 believed this, it could prefer a guess that
   leaves more candidates.

   Isotonic regression fixes this. When a later knot is lower than an earlier one, it replaces both
   with their weighted average.
4. h is piecewise linear in log(n) between knots, extended past the largest
   knot with the slope of the last segment. h(1) = 1 exactly: with one
   candidate left, S2 guesses it and wins.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fibble.env import GameRecord
from fibble.words import DATA_DIR

FIT_SEEDS = (100, 101, 102, 103, 104)
"""Seeds for the S2 runs that fit h. Must not overlap ``harness.EVAL_SEEDS``."""
MIN_SAMPLES = 30
_EXACT_UP_TO = 16
_BIN_RATIO = 1.25


def heuristic_path(lying: bool, data_dir: Path = DATA_DIR) -> Path:
    """Where the fitted h(|B|) for Fibble or Wordle is stored."""
    return data_dir / ("h_fibble.json" if lying else "h_wordle.json")


@dataclass(frozen=True)
class Heuristic:
    """h(n): expected guesses to finish from |B| = n (piecewise linear in log n)."""

    n: np.ndarray
    """Knot positions (mean |B| of each bin), strictly increasing, starting at 1."""
    h: np.ndarray
    """h at each knot, non-decreasing, h[0] == 1."""
    meta: dict

    def __post_init__(self) -> None:
        if self.n[0] != 1 or self.h[0] != 1.0:
            raise ValueError("h must start at h(1) = 1")
        if not (np.diff(self.n) > 0).all():
            raise ValueError("knots must be strictly increasing")
        if not (np.diff(self.h) >= 0).all():
            raise ValueError("h must be non-decreasing")

    def __call__(self, n) -> np.ndarray | float:
        """h(n) for a scalar or array of sizes n >= 1."""
        x = np.log(np.asarray(n, dtype=np.float64))
        knots = np.log(self.n)
        out = np.interp(x, knots, self.h)
        if len(knots) > 1:  # np.interp clamps; extend the last segment instead
            slope = (self.h[-1] - self.h[-2]) / (knots[-1] - knots[-2])
            out = np.where(x > knots[-1], self.h[-1] + slope * (x - knots[-1]), out)
        return float(out) if np.ndim(out) == 0 else out

    def to_json(self) -> dict:
        return {"n": self.n.tolist(), "h": self.h.tolist(), "meta": self.meta}

    @classmethod
    def from_json(cls, d: dict) -> Heuristic:
        return cls(
            np.array(d["n"], dtype=np.float64), np.array(d["h"], dtype=np.float64), d["meta"]
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Heuristic:
        try:
            return cls.from_json(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            raise FileNotFoundError(
                f"no heuristic at {path}; fit one with `uv run fibble fit-h --env ...`"
            ) from None


def samples(records: Iterable[GameRecord]) -> tuple[np.ndarray, np.ndarray, int]:
    """(n, r) samples from every turn of every game, plus the number of lost games."""
    ns, rs, losses = [], [], 0
    for rec in records:
        total = rec.num_guesses if rec.won else rec.max_guesses + 1
        losses += not rec.won
        for i, t in enumerate(rec.turns):
            ns.append(t.b_before)
            rs.append(total - i)
    return np.array(ns, dtype=np.int64), np.array(rs, dtype=np.float64), losses


def _bin_edges(max_n: int) -> list[int]:
    """Lower edges of the bins: 1, 2, ..., 16, then growing by a factor of 1.25."""
    edges = list(range(1, _EXACT_UP_TO + 1))
    while edges[-1] <= max_n:
        edges.append(max(edges[-1] + 1, int(np.ceil(edges[-1] * _BIN_RATIO))))
    return edges


def _pav(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted isotonic (non-decreasing) regression, pool adjacent violators."""
    # One entry per block of pooled points: its mean, total weight and number of points.
    means: list[float] = []
    weights: list[float] = []
    sizes: list[int] = []
    for yi, wi in zip(y.tolist(), w.tolist()):
        means.append(yi)
        weights.append(wi)
        sizes.append(1)
        # Merge backwards while the last two blocks are out of order.
        while len(means) > 1 and means[-2] > means[-1]:
            m2, w2, s2 = means.pop(), weights.pop(), sizes.pop()
            m1, w1, s1 = means.pop(), weights.pop(), sizes.pop()
            means.append((m1 * w1 + m2 * w2) / (w1 + w2))
            weights.append(w1 + w2)
            sizes.append(s1 + s2)
    return np.repeat(np.array(means), sizes)  # each block's mean, once per point


def fit(ns: np.ndarray, rs: np.ndarray, meta: dict | None = None) -> Heuristic:
    """Fit h from (n, r) samples. See the module docstring for the method.

    Samples with n = 1 are left out of the fit, and the knot (1, 1) is added
    exactly. Every sample has r >= 1, so the fitted knots are all >= 1 and h
    stays non-decreasing.
    """
    sel = ns >= 2
    ns, rs = ns[sel], rs[sel]
    knot_n, knot_h = np.array([1.0]), np.array([1.0])
    if len(ns):
        edges = _bin_edges(int(ns.max()))
        idx = np.searchsorted(edges, ns, side="right") - 1
        groups = []  # [sum of n, sum of r, count] per non-empty bin, in order of n
        for b in np.unique(idx):
            in_bin = idx == b
            groups.append([float(ns[in_bin].sum()), float(rs[in_bin].sum()), int(in_bin.sum())])
        # Merge each small bin into the next one, and a small last bin into the one before.
        merged: list[list[float]] = []
        for g in groups:
            if merged and merged[-1][2] < MIN_SAMPLES:
                merged[-1] = [a + b for a, b in zip(merged[-1], g)]
            else:
                merged.append(list(g))
        if len(merged) > 1 and merged[-1][2] < MIN_SAMPLES:
            last = merged.pop()
            merged[-1] = [a + b for a, b in zip(merged[-1], last)]
        # The bins don't overlap, so their mean n values are strictly increasing.
        counts = np.array([g[2] for g in merged], dtype=np.float64)
        knot_n = np.concatenate([knot_n, [g[0] / g[2] for g in merged]])
        knot_h = np.concatenate([knot_h, _pav(np.array([g[1] / g[2] for g in merged]), counts)])
    meta = dict(meta or {})
    meta.update(samples=len(ns), knots=len(knot_n))
    return Heuristic(knot_n, knot_h, meta)


def fit_from_records(records: Sequence[GameRecord], **meta) -> Heuristic:
    """Fit h(|B|) from finished S2 games; ``meta`` is stored with the fit."""
    ns, rs, losses = samples(records)
    return fit(ns, rs, {**meta, "games": len(records), "losses": losses})

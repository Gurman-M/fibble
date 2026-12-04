"""How much does S4's restricted follow-up search cost? Regret on 12 real positions.

S4 with ``pool=M`` runs its follow-up S2 search over only the top M guesses
(plus each B''s own candidates), instead of all 12,972. This module measures,
on 12 fixed mid-game Fibble positions, how often the pooled search picks the
same guess as the exact one, and its *regret*:

    regret = E_exact(pooled pick) - E_exact(exact pick)

in expected guesses, where E_exact is S4's value with the exact follow-up.
Time per move is measured for each setting (single process, no move cache).

Positions: answers CRANE and GHOST, openers SOARE, ROATE and TUILE, then UNTIL
and CHAMP, with random-liar lies drawn from ``default_rng(3)``. Every belief
with 15 to 800 candidates along those paths is used: 12 positions in all.

``fibble pool-check`` writes ``results/s4_pool_check.csv``; it takes about
20 minutes, almost all of it in the exact search. The committed file was
recorded on 1 Dec 2026 with this same code (moved here from a one-off script).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from fibble.belief import Belief
from fibble.env import AgentView
from fibble.patterns import lies
from fibble.scoring import guess_stats, information_gain, top_k
from fibble.strategies.beam import DEFAULT_K, BeamExpectimax
from fibble.words import WordLists

POOLS = (100, 300, 1000)
POSITION_SEED = 3


def positions(matrix: np.ndarray, words: WordLists) -> list[Belief]:
    """The 12 fixed mid-game Fibble beliefs (see the module docstring)."""
    out = []
    rng = np.random.default_rng(POSITION_SEED)
    for answer in ("crane", "ghost"):
        a = words.index_of(answer)
        for first in ("soare", "roate", "tuile"):
            b = Belief.initial(matrix, True)
            for w in (first, "until", "champ"):
                g = words.index_of(w)
                b = b.after(g, lies(int(matrix[g, a]))[int(rng.integers(10))].row)
                if 15 <= len(b) <= 800:
                    out.append(b)
    return out


def run_pool_check(matrix: np.ndarray, words: WordLists, progress: bool = True) -> pd.DataFrame:
    """One row per (position, setting): same pick?, regret and seconds per move."""
    exact = BeamExpectimax(matrix, use_cache=False)
    rng = np.random.default_rng(0)  # S4 ignores the view's rng; AgentView needs one
    rows = []
    for i, b in enumerate(positions(matrix, words), start=1):
        st = guess_stats(b)
        beam = top_k(information_gain(st), st.in_b, DEFAULT_K, maximize=True)
        t0 = time.perf_counter()
        exact_e = np.array([exact.expected_guesses(b, st, int(g)) for g in beam])
        t_exact = time.perf_counter() - t0
        # The exact pick, with S4's own tie-breaks.
        order = np.lexsort((np.arange(len(beam)), ~st.in_b[beam], np.round(exact_e, 9)))
        exact_pick = int(beam[order[0]])
        best = float(exact_e[order[0]])
        gap = float(np.sort(exact_e)[1] - np.sort(exact_e)[0])
        base = {"position": i, "b_size": len(b), "gap_1st_2nd": gap}
        rows.append({**base, "pool": "exact", "same_pick": True, "regret": 0.0, "time_s": t_exact})
        for p in POOLS:
            s = BeamExpectimax(matrix, pool=p, use_cache=False)
            t0 = time.perf_counter()
            pick = int(s.choose(AgentView(b, (), 8, rng)))
            seconds = time.perf_counter() - t0
            regret = float(exact_e[list(beam).index(pick)]) - best
            rows.append(
                {
                    **base,
                    "pool": str(p),
                    "same_pick": pick == exact_pick,
                    "regret": regret,
                    "time_s": seconds,
                }
            )
        if progress:
            print(f"position {i}: |B| = {len(b)}, exact {t_exact:.0f}s", flush=True)
    return pd.DataFrame(rows)


def summarize_pool_check(check: pd.DataFrame) -> pd.DataFrame:
    """Per setting: % same pick as exact, mean and max regret, mean time per move."""
    rows = []
    for pool, g in check.groupby("pool", sort=False):
        rows.append(
            {
                "pool": pool,
                "positions": len(g),
                "same_pick_pct": 100 * g.same_pick.mean(),
                "mean_regret": g.regret.mean(),
                "max_regret": g.regret.max(),
                "mean_time_s": g.time_s.mean(),
            }
        )
    order = {str(p): i for i, p in enumerate(POOLS)} | {"exact": len(POOLS)}
    return pd.DataFrame(rows).sort_values("pool", key=lambda s: s.map(order), ignore_index=True)


def pool_check_path(results_dir: Path) -> Path:
    """Where ``fibble pool-check`` writes its per-position table."""
    return results_dir / "s4_pool_check.csv"

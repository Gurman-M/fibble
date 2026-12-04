"""Analyses behind the E1–E4 results: why the strategies score as they do.

* Pooled vs exact S4: is the restricted follow-up search a safe approximation?
* Information per row: how many bits a row gives in Wordle and in Fibble.
* |B| over the game: how fast each strategy shrinks the candidate set.
* Adversarial losses: which answers are lost, by whom, and why they are hard.
* S5 pruning: how many guesses S5 scores exactly per move.
* Lie detection: how many rows it takes to pin down which tile lied.
* S4 calibration: S4's own predicted E(opener) against what it scored.
* What the liars do: which colour changes and tile positions they pick.

Most of these read full turn-by-turn traces (``results/traces/<run>.jsonl``,
written by ``fibble run --traces``). The run CSVs hold only the outcome of
each game. Functions take already-loaded records or frames, so they can be
tested on small inputs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from fibble.analysis import (
    _RESULT_FILE,
    MAIN_STRATEGIES,
    N_BOOT,
    cluster_bootstrap,
    label,
    paired_difference,
    score,
)
from fibble.belief import Belief
from fibble.env import AgentView, GameRecord, play_game
from fibble.harness import read_traces
from fibble.matrix import load_pattern_matrix
from fibble.patterns import LIES_PER_ROW, NUM_PATTERNS, decode, lies
from fibble.scoring import guess_stats, information_gain, pattern_histogram
from fibble.strategies.beam import BeamExpectimax
from fibble.strategies.minimax import Minimax
from fibble.traces import caught_rows
from fibble.words import WordLists, load_words

COLOURS = ("grey", "yellow", "green")
NUM_ANSWERS = 2315

# ---------------------------------------------------------------------------
# Loading traces
# ---------------------------------------------------------------------------


def trace_files(traces_dir: Path) -> dict[tuple[str, str], Path]:
    """Full-run trace files by (strategy, env); subset runs are skipped."""
    out = {}
    for path in sorted(traces_dir.glob("*.jsonl")):
        m = _RESULT_FILE.match(path.with_suffix(".csv").name)
        if m is not None:
            out[(m["strategy"], m["env"])] = path
    return out


def load_records(
    traces_dir: Path, words: WordLists, strategies: Iterable[str] = MAIN_STRATEGIES
) -> dict[tuple[str, str], list[GameRecord]]:
    """Records of every full run with traces, for the given strategies."""
    wanted = set(strategies)
    return {
        key: read_traces(path, words)
        for key, path in trace_files(traces_dir).items()
        if key[0] in wanted
    }


def turns_frame(records: dict[tuple[str, str], list[GameRecord]]) -> pd.DataFrame:
    """One row per turn of every game, with |B| before and after the row.

    ``win`` marks the winning guess, whose row carries no information about
    which candidate is the answer (the game is over).
    """
    rows = []
    for (strategy, env), recs in records.items():
        for r in recs:
            for i, t in enumerate(r.turns, start=1):
                rows.append(
                    (
                        strategy,
                        env,
                        r.answer,
                        r.seed,
                        r.won,
                        i,
                        t.guess == r.answer,
                        t.true_row,
                        t.lie_tile,
                        t.lie_colour,
                        t.b_before,
                        t.b_after,
                    )
                )
    cols = [
        "strategy",
        "env",
        "answer",
        "seed",
        "won",
        "turn",
        "win",
        "true_row",
        "lie_tile",
        "lie_colour",
        "b_before",
        "b_after",
    ]
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# 1. Pooled vs exact S4
# ---------------------------------------------------------------------------

POOL_RUNS = {"s4-exact": "exact follow-up", "s4-p100": "pooled (M = 100)"}
POOL_SUFFIX = "_random_seeds0_limit100"


def pool_validation(
    results_dir: Path, words: WordLists, n_boot: int = N_BOOT
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """S4 pooled (M = 100) vs exact on the same 100 random-liar games (seed 0).

    Returns (per-run table, comparison table), or None if the runs are missing.
    The comparison has the paired difference in guesses and, from the traces,
    the share of moves where both picked the same guess. Moves are compared
    only while the two games are still identical (same guesses so far, hence
    the same lies and the same B); after the first different pick the games
    no longer share positions.
    """
    runs = {}
    for name in POOL_RUNS:
        path = results_dir / f"{name}{POOL_SUFFIX}.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path)
        df["score"] = score(df)
        runs[name] = df
    per_run = []
    for name, df in runs.items():
        mean, lo, hi = cluster_bootstrap(df.score.to_numpy(), df.answer.to_numpy(), n_boot)
        per_run.append(
            {
                "S4 follow-up": POOL_RUNS[name],
                "Games": len(df),
                "Win %": f"{100 * df.won.mean():.1f}",
                "Mean guesses [95% CI]": f"{mean:.3f} [{lo:.3f}, {hi:.3f}]",
            }
        )
    pooled, exact = runs["s4-p100"], runs["s4-exact"]
    d, lo, hi = paired_difference(pooled, exact, n_boot)
    m = pooled.merge(exact, on=["answer", "seed"], suffixes=("_p", "_e"), validate="one_to_one")
    diff = m.score_p - m.score_e
    rows = [
        ("Paired difference, pooled − exact [95% CI]", f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"),
        ("Largest per-game difference", f"{int(diff.abs().max())} guesses"),
        ("Games with a different guess count", f"{int((diff != 0).sum())} of {len(m)}"),
    ]
    traces = {n: results_dir / "traces" / f"{n}{POOL_SUFFIX}.jsonl" for n in POOL_RUNS}
    if all(p.exists() for p in traces.values()):
        agree = move_agreement(
            read_traces(traces["s4-p100"], words), read_traces(traces["s4-exact"], words)
        )
        rows += [
            (
                "Same pick, all shared moves",
                f"{agree['same']} of {agree['moves']} ({100 * agree['same'] / agree['moves']:.1f}%)",
            ),
            (
                "Same pick, shared moves with |B| ≥ 3",
                (
                    f"{agree['same_open']} of {agree['moves_open']} "
                    f"({100 * agree['same_open'] / max(agree['moves_open'], 1):.1f}%)"
                ),
            ),
            (
                "Games with identical guesses throughout",
                f"{agree['identical']} of {agree['games']}",
            ),
        ]
    return pd.DataFrame(per_run), pd.DataFrame(rows, columns=["Measure", "Value"])


def move_agreement(a: Sequence[GameRecord], b: Sequence[GameRecord]) -> dict[str, int]:
    """Compare picks move by move in paired games, up to their first difference.

    With |B| <= 2 the pick is (nearly) forced, so ``moves_open`` counts only
    positions with at least 3 candidates.
    """
    by_key = {(r.answer, r.seed): r for r in b}
    out = Counter()
    for ra in a:
        rb = by_key[(ra.answer, ra.seed)]
        out["games"] += 1
        same_all = len(ra.turns) == len(rb.turns)
        for ta, tb in zip(ra.turns, rb.turns, strict=False):
            out["moves"] += 1
            open_ = ta.b_before >= 3
            out["moves_open"] += open_
            if ta.guess != tb.guess:
                same_all = False
                break
            out["same"] += 1
            out["same_open"] += open_
        out["identical"] += same_all
    return dict(out)


# ---------------------------------------------------------------------------
# 2. Information per row
# ---------------------------------------------------------------------------


def information_per_row(turns: pd.DataFrame) -> pd.DataFrame:
    """Mean bits per row, log2(|B| before / |B| after), per strategy and env.

    Winning rows are left out: they end the game rather than narrow B.
    """
    t = turns.loc[~turns.win]
    bits = np.log2(t.b_before / t.b_after)
    g = t.assign(bits=bits).groupby(["strategy", "env"], sort=False)
    return g.agg(
        rows=("bits", "size"), mean_bits=("bits", "mean"), median_bits=("bits", "median")
    ).reset_index()


def opener_information(
    matrix: np.ndarray,
    words: WordLists,
    openers: Sequence[str] = ("salet", "soare", "slate", "roate", "raise"),
) -> tuple[pd.DataFrame, dict[str, tuple[str, float]]]:
    """I(answer; row | g) of some openers, and the best opener, in Wordle and in Fibble.

    Fibble uses the random-liar model (a uniformly random one-tile lie), the
    model S2 maximizes. Returns (table, {"wordle"/"fibble": (best word, bits)}).
    """
    info, best = {}, {}
    for env, lying in (("wordle", False), ("fibble", True)):
        i = information_gain(guess_stats(Belief.initial(matrix, lying)))
        info[env] = i
        g = int(np.argmax(i))
        best[env] = (words.guesses[g], float(i[g]))
    names = list(dict.fromkeys([best["wordle"][0], best["fibble"][0], *openers]))
    rows = []
    for w in names:
        g = words.index_of(w)
        rows.append(
            {
                "Opener": w.upper(),
                "Wordle bits": f"{info['wordle'][g]:.3f}",
                "Fibble bits": f"{info['fibble'][g]:.3f}",
                "Fibble / Wordle": f"{info['fibble'][g] / info['wordle'][g]:.2f}",
            }
        )
    return pd.DataFrame(rows), best


# ---------------------------------------------------------------------------
# 3. |B| over the game
# ---------------------------------------------------------------------------


def b_trajectory(turns: pd.DataFrame) -> pd.DataFrame:
    """Geometric mean and median of |B| at the start of each turn, per strategy and env.

    Only games still going at turn t count towards turn t, so late turns are
    averaged over the harder games.
    """
    g = turns.assign(logb=np.log(turns.b_before)).groupby(["strategy", "env", "turn"], sort=False)
    out = g.agg(games=("logb", "size"), logb=("logb", "mean"), median=("b_before", "median"))
    out["geo_mean"] = np.exp(out.pop("logb"))
    return out.reset_index()


# ---------------------------------------------------------------------------
# 4. Adversarial losses
# ---------------------------------------------------------------------------


def lost_answers(df: pd.DataFrame, env: str = "adversarial") -> dict[str, list[str]]:
    """Lost answers per strategy (sorted), from the run CSVs."""
    lost = df.loc[(df.env == env) & (df.won == 0)]
    return {s: sorted(g.answer) for s, g in lost.groupby("strategy", sort=False)}


def loss_overlap(lost: dict[str, list[str]], strategies: Sequence[str]) -> pd.DataFrame:
    """Answers lost by both strategies, for every pair (the diagonal is each total)."""
    sets = {s: set(lost.get(s, [])) for s in strategies}
    rows = []
    for a in strategies:
        row: dict[str, str | int] = {"Strategy": label(a)}
        for b in strategies:
            row[label(b).split()[0]] = len(sets[a] & sets[b])
        rows.append(row)
    return pd.DataFrame(rows)


def word_families(answers: Sequence[str]) -> dict[str, tuple[str, int]]:
    """Each answer's largest family: answers equal to it in 4 of 5 positions.

    Returns {word: (template, size)}, e.g. "catch" -> ("_ATCH", 7), where size
    counts the word itself. Such families are hard for any strategy: one row
    can rule out only a few of them at a time, and a lie can keep any of them.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for w in answers:
        for i in range(5):
            groups[w[:i] + "_" + w[i + 1 :]].append(w)
    out = {}
    for w in answers:
        key = max((w[:i] + "_" + w[i + 1 :] for i in range(5)), key=lambda k: len(groups[k]))
        out[w] = (key.upper(), len(groups[key]))
    return out


def adversarial_losses(
    df: pd.DataFrame,
    strategies: Sequence[str],
    words: WordLists,
    turns: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Losses against the adversarial liar.

    Returns:
    * per strategy: number lost, |B| when the guesses ran out (if traces are
      given), and the answers;
    * per lost answer: its largest word family and which strategies lost it;
    * family size of lost answers vs all answers.
    """
    lost = lost_answers(df)
    fam = word_families(words.answers)
    end_b = {}
    if turns is not None:
        last = turns.loc[(turns.env == "adversarial") & ~turns.won.astype(bool)]
        last = last.sort_values("turn").groupby(["strategy", "answer"]).b_after.last()
        end_b = {s: last.loc[s] for s in strategies if s in last.index.get_level_values(0)}
    per_strategy = []
    for s in strategies:
        answers = lost.get(s, [])
        row = {"Strategy": label(s), "Lost": len(answers)}
        if turns is not None:
            b = end_b.get(s)
            row["|B| at the end: median (range)"] = (
                "–" if b is None or b.empty else f"{b.median():.0f} ({b.min()}–{b.max()})"
            )
        row["Lost answers"] = ", ".join(a.upper() for a in answers)
        per_strategy.append(row)
    union = sorted({a for s in strategies for a in lost.get(s, [])})
    short = {s: label(s).split()[0] for s in strategies}
    per_answer = [
        {
            "Answer": a.upper(),
            "Family": fam[a][0],
            "Family size": fam[a][1],
            "Lost by": " ".join(short[s] for s in strategies if a in lost.get(s, [])),
        }
        for a in union
    ]
    per_answer.sort(key=lambda r: (-len(r["Lost by"]), -r["Family size"], r["Answer"]))
    sizes_all = np.array([fam[a][1] for a in words.answers])
    contrast = []
    for name, sizes in (
        ("All answers", sizes_all),
        ("Lost by S2–S5 (any)", np.array([fam[a][1] for a in union])),
        ("Lost by S5", np.array([fam[a][1] for a in lost.get("s5", [])])),
    ):
        if len(sizes):
            contrast.append(
                {
                    "Answers": name,
                    "Count": len(sizes),
                    "Median family size": f"{np.median(sizes):.0f}",
                    "Family size ≥ 5": f"{100 * (sizes >= 5).mean():.0f}%",
                }
            )
    return pd.DataFrame(per_strategy), pd.DataFrame(per_answer), pd.DataFrame(contrast)


def win_rate_vs(
    df: pd.DataFrame,
    strategies: Sequence[str],
    ref: str = "s5",
    env: str = "adversarial",
    n_boot: int = N_BOOT,
) -> pd.DataFrame:
    """Paired win-rate difference, ``ref`` minus each other strategy, with 95% CIs."""
    base = df.loc[(df.strategy == ref) & (df.env == env)]
    rows = []
    for s in strategies:
        if s == ref:
            continue
        other = df.loc[(df.strategy == s) & (df.env == env)]
        if other.empty or base.empty:
            continue
        d, lo, hi = paired_difference(base, other, n_boot, column="won")
        rows.append(
            {
                "Comparison": f"{label(ref).split()[0]} − {label(s).split()[0]}",
                "Win % difference [95% CI]": f"{100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. S5 pruning
# ---------------------------------------------------------------------------


def pigeonhole_bound(hist: np.ndarray) -> np.ndarray:
    """The dropped "bound 2" for Fibble: ceil(10·m / min(243, 10·#groups)).

    m = |B| - [g in B] candidates fall into #groups true-row groups. Each
    candidate puts its 10 lies on 10 different shown rows, and only
    min(243, 10·#groups) rows can be shown, so some row gets at least the
    stated share of the 10·m lies; each candidate counts once per row.
    """
    m = hist.sum(axis=1).astype(np.int64)
    groups = (hist > 0).sum(axis=1)
    cap = np.minimum(NUM_PATTERNS, LIES_PER_ROW * groups)
    return np.where(groups > 0, -(-LIES_PER_ROW * m // np.maximum(cap, 1)), 0)


class _RecordingMinimax(Minimax):
    """S5 that logs, for every move with a search, |B|, guesses scored and bound-2 wins.

    Results are memoized by history, like S5's own move cache, so the opening
    (and every repeated position) is searched once per process but logged for
    every move.
    """

    def __init__(self, matrix: np.ndarray):
        super().__init__(matrix, use_cache=True)
        self._stats: dict[tuple, tuple[int, int, int]] = {}
        self._key: tuple = ()
        self.log: list[tuple[int, int, int]] = []

    def choose(self, view: AgentView) -> int:
        self._key = (view.belief.lying, view.history)
        pick = super().choose(view)
        if len(view.belief) > 1:
            self.log.append(self._stats[self._key])
        return pick

    def search(self, b: Belief) -> int:
        pick = super().search(b)
        hist = pattern_histogram(b.matrix, b.candidates)
        larger = int((pigeonhole_bound(hist) > hist.max(axis=1)).sum()) if b.lying else -1
        self._stats[self._key] = (len(b), self.last_scored, larger)
        return pick


_worker: dict = {}


def _pruning_init(matrix: np.ndarray | None = None) -> None:
    _worker["matrix"] = load_pattern_matrix(load_words()) if matrix is None else matrix
    _worker["strategy"] = _RecordingMinimax(_worker["matrix"])


def _pruning_game(job: tuple[str, int, int]) -> list[tuple]:
    env, answer, seed = job
    s = _worker["strategy"]
    s.log = []
    play_game(s, _worker["matrix"], answer, env, seed)
    return [(env, answer, seed, i, *row) for i, row in enumerate(s.log, start=1)]


def s5_pruning_run(
    envs: dict[str, Sequence[int]],
    workers: int = 1,
    num_answers: int = NUM_ANSWERS,
    matrix: np.ndarray | None = None,
) -> pd.DataFrame:
    """Replay S5's games and log every searched move (|B| >= 2).

    ``envs`` maps env -> seeds. Columns: env, answer, seed, move (counting
    searched moves only), b_size, scored (guesses scored exactly) and
    bound2_larger (guesses where bound 2 beats the histogram bound; -1 in
    Wordle, where the histogram bound is exact). ``matrix`` is used only with
    one worker (workers load the cached matrix themselves).
    """
    jobs = [
        (env, a, seed) for env, seeds in envs.items() for seed in seeds for a in range(num_answers)
    ]
    if workers <= 1:
        _pruning_init(matrix)
        parts = [_pruning_game(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers, initializer=_pruning_init) as ex:
            parts = list(ex.map(_pruning_game, jobs, chunksize=64))
    cols = ["env", "answer", "seed", "move", "b_size", "scored", "bound2_larger"]
    return pd.DataFrame([row for part in parts for row in part], columns=cols)


def pruning_summary(moves: pd.DataFrame, num_guesses: int = 12972) -> pd.DataFrame:
    """Per env: guesses S5 scores exactly per searched move, and bound 2's record."""
    rows = []
    for env, g in moves.groupby("env", sort=False):
        b2 = g.bound2_larger
        rows.append(
            {
                "Env": env,
                "Searched moves": len(g),
                "Scored per move: mean": f"{g.scored.mean():.0f}",
                "median": f"{g.scored.median():.0f}",
                "max": int(g.scored.max()),
                "Mean % of all guesses": f"{100 * g.scored.mean() / num_guesses:.1f}%",
                "Moves where bound 2 is larger for some guess": "n/a (exact in Wordle)"
                if (b2 < 0).all()
                else f"{int((b2 > 0).sum())}",
                "Guesses where bound 2 is larger": "–"
                if (b2 < 0).all()
                else f"{100 * b2.clip(lower=0).sum() / (len(g) * num_guesses):.4f}%",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 9. Lie detection
# ---------------------------------------------------------------------------

CATCH_BUCKETS = (
    "same row",
    "1 row later",
    "2 rows later",
    "3+ rows later",
    "only by the win",
    "never (lost)",
)


def lie_detection(
    records: dict[tuple[str, str], list[GameRecord]], matrix: np.ndarray
) -> pd.DataFrame:
    """How many rows after a lie it is caught, as % of lies, per strategy and env.

    A lie on row r is caught after row j when every candidate left after row j
    agrees on which tile lied (see ``fibble.traces``). Lies still open when the
    game is won are caught "only by the win"; in a lost game they are never caught.
    """
    rows = []
    for (strategy, env), recs in records.items():
        if env == "wordle":
            continue
        counts = Counter()
        delays = []
        for r in recs:
            for i, c in enumerate(caught_rows(r, matrix)):
                if r.turns[i].lie_tile is None:
                    continue
                if c is None:
                    counts["never (lost)"] += 1
                elif r.turns[c].guess == r.answer:
                    counts["only by the win"] += 1
                else:
                    d = c - i
                    delays.append(d)
                    counts[
                        ("same row", "1 row later", "2 rows later")[d] if d < 3 else "3+ rows later"
                    ] += 1
        total = sum(counts.values())
        row = {"strategy": strategy, "env": env, "lies": total}
        row.update({k: 100 * counts[k] / total for k in CATCH_BUCKETS})
        row["mean_delay_if_caught"] = float(np.mean(delays)) if delays else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 10. S4 calibration
# ---------------------------------------------------------------------------


def s4_opening_values(matrix: np.ndarray, words: WordLists) -> dict[bool, tuple[str, float]]:
    """S4's opener and its own predicted E(opener), for Wordle (False) and Fibble (True).

    This reruns the opening search (about 1 s for Wordle and 4 s for Fibble).
    """
    s4 = BeamExpectimax(matrix, use_cache=False)
    out = {}
    for lying in (False, True):
        b = Belief.initial(matrix, lying)
        beam, values, stats = s4.beam_values(b)
        order = np.lexsort((np.arange(len(beam)), ~stats.in_b[beam], np.round(values, 9)))
        g = int(beam[order[0]])
        out[lying] = (words.guesses[g], float(values[order[0]]))
    return out


def s4_calibration(summary: pd.DataFrame, opening: dict[bool, tuple[str, float]]) -> pd.DataFrame:
    """S4's predicted E(opener) next to its measured mean guesses, per env."""
    rows = []
    for env in ("wordle", "random", "adversarial"):
        r = summary.loc[(summary.strategy == "s4-p100") & (summary.env == env)]
        if r.empty:
            continue
        r = r.iloc[0]
        word, e = opening[env != "wordle"]
        rows.append(
            {
                "Env": env,
                "Opener": word.upper(),
                "Model": "no lies" if env == "wordle" else "random liar",
                "Predicted E(opener)": f"{e:.3f}",
                "Measured mean [95% CI]": f"{r['mean']:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]",
                "Measured − predicted": f"{r['mean'] - e:+.3f}",
                "Mean when won": f"{r.mean_won:.3f}",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 11. What the liars do
# ---------------------------------------------------------------------------


def adversarial_rows(
    records: dict[tuple[str, str], list[GameRecord]],
    matrix: np.ndarray,
    strategies: Sequence[str],
) -> pd.DataFrame:
    """Every lie the adversarial liar told, and whether its choice was a tie.

    The liar keeps the lie that leaves the most candidates. When several lies
    leave the same, largest number, it takes the first in ``patterns.lies``
    order (tile 1 first), so ties bias the tile shares; ``tied`` marks them.
    Columns: strategy, tile (1-5), change ("grey → yellow", ...), tied.
    """
    rows = []
    for (strategy, env), recs in records.items():
        if env != "adversarial" or strategy not in strategies:
            continue
        for r in recs:
            b = Belief.initial(matrix, True)
            for t in r.turns:
                if t.lie_tile is None or t.lie_colour is None:
                    break  # the winning guess
                sizes = [len(b.after(t.guess, o.row)) for o in lies(t.true_row)]
                true_colour = decode(t.true_row)[t.lie_tile]
                change = f"{COLOURS[true_colour]} → {COLOURS[t.lie_colour]}"
                rows.append((strategy, t.lie_tile + 1, change, sizes.count(max(sizes)) > 1))
                b = b.after(t.guess, t.shown_row)
    return pd.DataFrame(rows, columns=["strategy", "tile", "change", "tied"])


def liar_choices(
    turns: pd.DataFrame, strategies: Sequence[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of lies by colour change (true -> shown) and by tile, per liar.

    Pooled over ``strategies``. The random liar picks uniformly among the 10
    lies of each row, so its shares show what the rows allow; the difference
    to the adversarial column is the adversary's preference.
    """
    t = turns.loc[
        turns.lie_tile.notna() & turns.strategy.isin(strategies) & (turns.env != "wordle")
    ]
    if t.empty:
        return pd.DataFrame(), pd.DataFrame()
    tiles = t.lie_tile.astype(int).to_numpy()
    true_colour = np.array(
        [decode(int(row))[tile] for row, tile in zip(t.true_row, tiles, strict=True)]
    )
    t = t.assign(
        change=[
            f"{COLOURS[a]} → {COLOURS[int(b)]}"
            for a, b in zip(true_colour, t.lie_colour, strict=True)
        ],
        tile=tiles + 1,
    )
    envs = [e for e in ("random", "adversarial") if (t.env == e).any()]

    def shares(col: str, order: list) -> pd.DataFrame:
        out = pd.DataFrame({col: order})
        for env in envs:
            c = t.loc[t.env == env, col].value_counts(normalize=True)
            out[f"{env.capitalize()} liar"] = [f"{100 * c.get(k, 0.0):.1f}%" for k in order]
        return out

    changes = [f"{COLOURS[a]} → {COLOURS[b]}" for a in range(3) for b in range(3) if a != b]
    return shares("change", changes).rename(columns={"change": "True → shown"}), shares(
        "tile", [1, 2, 3, 4, 5]
    ).rename(columns={"tile": "Tile"})


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------

S5_PRUNING_FILE = "s5_pruning.csv"


def _fmt_pct(x: float) -> str:
    return f"{x:.1f}"


def write_sections(
    rep,
    df: pd.DataFrame,
    summary: pd.DataFrame,
    strategies: Sequence[str],
    results_dir: Path,
    n_boot: int = N_BOOT,
) -> None:
    """Add the diagnostic sections to ``rep`` (an ``analysis.Report``)."""
    from fibble import plots
    from fibble.heuristic import Heuristic, heuristic_path
    from fibble.poolcheck import pool_check_path, summarize_pool_check

    out_dir = rep.out_dir
    words = load_words()
    matrix = load_pattern_matrix(words)
    strategies = list(strategies)
    searching = [s for s in strategies if s != "s1"]  # S2-S5: S1 is the random baseline

    records = load_records(results_dir / "traces", words, strategies)
    have = sorted(records)
    missing = [
        f"{s}_{e}"
        for s in strategies
        for e in ("wordle", "random", "adversarial")
        if _run_exists(df, s, e) and (s, e) not in records
    ]
    turns = turns_frame(records) if records else None

    # 1. Pooled vs exact S4 ---------------------------------------------------
    rep.lines("", "## Validation: S4's restricted follow-up search (M = 100) vs exact")
    pv = pool_validation(results_dir, words, n_boot)
    if pv is not None:
        runs, comparison = pv
        rep.lines(
            "",
            "The same 100 random-liar games (first 100 answers, seed 0) played with both settings.",
        )
        rep.table("pool_vs_exact_runs", runs)
        rep.table("pool_vs_exact_moves", comparison)
    check_path = pool_check_path(results_dir)
    if check_path.exists():
        pc = summarize_pool_check(pd.read_csv(check_path, dtype={"pool": str}))
        table = pd.DataFrame(
            {
                "Follow-up pool M": pc.pool,
                "Same pick as exact": [f"{x:.0f}%" for x in pc.same_pick_pct],
                "Mean regret": [f"{x:.4f}" for x in pc.mean_regret],
                "Max regret": [f"{x:.4f}" for x in pc.max_regret],
                "Time per move": [f"{x:.2f} s" for x in pc.mean_time_s],
            }
        )
        rep.lines(
            "",
            "On 12 fixed mid-game Fibble positions (|B| from 22 to 471; `fibble pool-check`). "
            "Regret = exact E of the pooled pick minus exact E of the exact pick, in guesses.",
        )
        rep.table("pool_regret_12_positions", table)

    # 2. Information per row ------------------------------------------------------
    rep.lines("", "## Information per row")
    opener, best = opener_information(matrix, words)
    rep.lines(
        "",
        "Mutual information I(answer; row | opener) at the start of the game; Fibble uses the "
        "random-liar model.",
    )
    rep.table("opener_information", opener)
    if turns is not None:
        ipr = information_per_row(turns)
        ipr.to_csv(out_dir / "information_per_row.csv", index=False)
        piv = ipr.pivot(index="strategy", columns="env", values="mean_bits")
        table = pd.DataFrame({"Strategy": [label(s) for s in piv.index]})
        for env in ("wordle", "random", "adversarial"):
            if env in piv.columns:
                table[plots.ENV_SHORT[env]] = [f"{x:.2f}" for x in piv[env]]
        rep.lines(
            "",
            "Mean bits per row, log2(|B| before / |B| after), over all rows except the winning one.",
        )
        rep.table("information_per_row", table)
        if "s4-p100" in piv.index and {"wordle", "random"} <= set(piv.columns):
            w, r = piv.loc["s4-p100", "wordle"], piv.loc["s4-p100", "random"]
            rep.lines(
                "",
                f"**In one sentence:** a Fibble row (random liar) is worth {r:.2f} bits to S4 vs "
                f"{w:.2f} in Wordle ({100 * r / w:.0f}%); the best opener gives "
                f"{best['fibble'][1]:.2f} bits ({best['fibble'][0].upper()}) in Fibble vs "
                f"{best['wordle'][1]:.2f} ({best['wordle'][0].upper()}) in Wordle.",
            )

    # 3. |B| over the game ----------------------------------------------------------
    if turns is not None:
        traj = b_trajectory(turns)
        traj.to_csv(out_dir / "b_trajectory.csv", index=False)
        rep.figures.append(plots.b_trajectory(traj, strategies, out_dir / "b_trajectory.png"))

    # 4. Adversarial losses -----------------------------------------------------------
    rep.lines("", "## Adversarial losses")
    per_s, per_a, contrast = adversarial_losses(df, searching, words, turns)
    s1_lost = int(((df.strategy == "s1") & (df.env == "adversarial") & (df.won == 0)).sum())
    rep.lines("", f"S1 (random baseline) loses {s1_lost} games; they are not listed.")
    rep.table("adversarial_losses", per_s)
    if turns is not None:
        lost_turns = turns.loc[
            (turns.env == "adversarial") & ~turns.won.astype(bool) & turns.strategy.isin(searching)
        ]
        end = lost_turns.sort_values("turn").groupby(["strategy", "answer"]).b_after.last()
        if len(end):
            rep.lines(
                "",
                f"In {int((end == 1).sum())} of {len(end)} losses by S2–S5, |B| = 1 after the "
                "last guess: the agent knew the answer but had no guess left.",
            )
    rep.lines("", "Answers lost by both strategies (diagonal: each strategy's total).")
    rep.table("adversarial_loss_overlap", loss_overlap(lost_answers(df), strategies))
    per_a.to_csv(out_dir / "adversarial_lost_answers.csv", index=False)
    shared = per_a.loc[per_a["Lost by"].str.count("S") >= 2]
    families = Counter(per_a.loc[per_a["Family size"] >= 4, "Family"]).most_common(8)
    rep.lines(
        "",
        "Each lost answer's largest *family*: answers that match it in 4 of 5 positions "
        "(e.g. _ATCH). One row can split such a family only a few ways, and a lie can keep "
        f"any member alive. Below: the {len(shared)} answers lost by two or more of S2–S5 "
        f"(all {len(per_a)} are in adversarial_lost_answers.csv).",
    )
    rep.table("adversarial_lost_answers", shared)
    rep.lines(
        "",
        "Families (size ≥ 4) with the most lost answers among S2–S5: "
        + ", ".join(f"{f} ({n})" for f, n in families)
        + ".",
    )
    rep.table("adversarial_family_sizes", contrast)
    rep.lines("", "Paired win-rate difference against the adversarial liar (S5 minus each).")
    rep.table("adversarial_win_rate_vs_s5", win_rate_vs(df, strategies, n_boot=n_boot))

    # 5. S5 pruning ---------------------------------------------------------------------
    rep.lines("", "## S5 pruning")
    prune_path = results_dir / S5_PRUNING_FILE
    if prune_path.exists():
        rep.lines(
            "",
            "Guesses S5 scores exactly per move (of 12,972), over every move with |B| ≥ 2 in "
            "its full runs. Bound 2 is the dropped pigeonhole bound; see `strategies/minimax.py`.",
        )
        rep.table("s5_pruning", pruning_summary(pd.read_csv(prune_path)))
    else:
        rep.lines(
            "", f"Not measured yet: run `fibble s5-pruning` (writes results/{S5_PRUNING_FILE})."
        )

    # 6. h(|B|) figure ------------------------------------------------------------------------
    curves = {
        "Fibble": Heuristic.load(heuristic_path(True)),
        "Wordle": Heuristic.load(heuristic_path(False)),
    }
    rep.figures.append(plots.heuristic_curves(curves, out_dir / "h_curves.png"))

    # 9. Lie detection -------------------------------------------------------------------------
    if records:
        caught = lie_detection(records, matrix)
        if not caught.empty:
            caught.to_csv(out_dir / "lie_detection.csv", index=False)
            table = pd.DataFrame(
                {
                    "Strategy": [label(s) for s in caught.strategy],
                    "Liar": [plots.ENV_SHORT[e] for e in caught.env],
                    "Lies": caught.lies,
                    **{f"{k} (%)": [_fmt_pct(x) for x in caught[k]] for k in CATCH_BUCKETS},
                    "Mean rows to catch": [f"{x:.2f}" for x in caught.mean_delay_if_caught],
                }
            )
            rep.lines(
                "",
                "## Lie detection",
                "",
                "When each lie is caught: the first row after which every remaining candidate "
                "agrees on which tile lied. Share of all lies; the mean counts only lies caught "
                "before the win.",
            )
            rep.table("lie_detection", table)

    # 10. S4 calibration --------------------------------------------------------------------------
    rep.lines(
        "",
        "## S4 calibration",
        "",
        "S4's own prediction E(opener) assumes a random liar and no guess limit. It is close "
        "in Wordle and against the random liar, but far too optimistic against the adversary.",
    )
    rep.table("s4_calibration", s4_calibration(summary, s4_opening_values(matrix, words)))

    # 11. What the liars do -----------------------------------------------------------------------
    changes, tiles = liar_choices(turns, searching) if turns is not None else (None, None)
    if changes is not None and tiles is not None and not changes.empty:
        rep.lines(
            "",
            "## What the liars do",
            "",
            "Share of lies by colour change and by tile, pooled over S2–S5's games. The random "
            "liar picks uniformly among each row's 10 lies, so its column shows what rows allow.",
        )
        adv = adversarial_rows(records, matrix, searching)
        if not adv.empty:
            tied = 100 * adv.tied.mean()
            rep.lines(
                "",
                f"In {tied:.1f}% of adversarial rows several lies tie for the most candidates "
                "left; ties go to the first lie in order (tile 1 first). The last column leaves "
                "those rows out, so it shows the adversary's real preferences.",
            )
            untied = adv.loc[~adv.tied]
            col = "Adversarial, untied rows"
            for table, key, src in ((changes, "True → shown", "change"), (tiles, "Tile", "tile")):
                share = untied[src].value_counts(normalize=True)
                table[col] = [f"{100 * share.get(k, 0.0):.1f}%" for k in table[key]]
        rep.table("liar_colour_changes", changes)
        rep.table("liar_tiles", tiles)

    if missing or not have:
        rep.lines(
            "",
            "**Trace coverage.** Sections built from traces use: "
            + (", ".join(f"{s}_{e}" for s, e in have) or "none")
            + ". Missing: "
            + (", ".join(missing) or "none")
            + " (rerun with `--traces` into results/traces/).",
        )


def _run_exists(df: pd.DataFrame, strategy: str, env: str) -> bool:
    return bool(((df.strategy == strategy) & (df.env == env)).any())

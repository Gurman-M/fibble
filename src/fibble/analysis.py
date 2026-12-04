"""Tables and figures for the report: metrics, E1–E4, timing and example traces.

Inputs (all under ``results/``):

* ``<strategy>_<env>.csv``: full evaluation runs, one row per game. Only files
  named exactly like this are read, so subset runs such as
  ``s4-p100_random_seeds0_limit100.csv`` never mix into the tables.
* ``timing/traces/*.jsonl``: single-worker, no-cache runs on a sample of answers
  (``fibble run ... --sample 50 --workers 1 --no-cache --traces``). Only these
  give move times fit for the report; see ``harness`` for why.

Scoring. A game's *score* is its guess count, and a lost game scores
``max_guesses + 1``: 7 in Wordle, 9 in Fibble. "Mean guesses" is the mean
score, so losses count against a strategy. "Mean when won" ignores losses.

Confidence intervals are 95% percentile bootstraps that resample *answers*, keeping
all seeds of an answer together. Games of the same answer under different
seeds are correlated (same word, different lies), so resampling single games
would make the intervals too narrow. With one seed this is the ordinary
bootstrap over games. In the deterministic environments every strategy plays
all 2,315 answers, so the interval describes how the mean would vary over
answer lists like this one, not run-to-run noise.

Differences between strategies are paired: both play the same (answer, seed)
games against the same lies, and the bootstrap resamples the per-answer
differences.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from fibble.env import MAX_GUESSES, MODES
from fibble.harness import RESULTS_DIR

ENV_LABELS = {
    "wordle": "Wordle (no lies)",
    "random": "Fibble, random liar",
    "adversarial": "Fibble, adversarial liar",
}
MAIN_STRATEGIES = ("s1", "s2", "s3", "s4-p100", "s5")
STRATEGY_LABELS = {
    "s1": "S1 random",
    "s2": "S2 max information",
    "s3": "S3 expected size",
    "s4-p100": "S4 beam expectimax",
    "s5": "S5 minimax",
}
LIAR_MODEL = {
    "s1": "none",
    "s2": "random liar",
    "s3": "random liar",
    "s4-p100": "random liar",
    "s5": "worst case",
}
BEAM_WIDTHS = (5, 10, 20, 40)
N_BOOT = 2000

_RESULT_FILE = re.compile(r"^(?P<strategy>[^_]+)_(?P<env>wordle|random|adversarial)\.csv$")
_S4_NAME = re.compile(r"^s4(?:-k(?P<k>\d+))?-p100$")


def label(strategy: str) -> str:
    """The report's name for a strategy id (S4 beam runs other than k = 20 get "S4 k=5" etc.)."""
    if strategy in STRATEGY_LABELS:
        return STRATEGY_LABELS[strategy]
    k = beam_width(strategy)
    return f"S4 k={k}" if k is not None else strategy


def beam_width(strategy: str) -> int | None:
    """k for a pooled S4 run name ("s4-p100" -> 20, "s4-k5-p100" -> 5), else None."""
    m = _S4_NAME.match(strategy)
    if m is None:
        return None
    return int(m["k"]) if m["k"] else 20


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_results(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Every full evaluation run in ``results_dir``, with a ``score`` column added."""
    frames = []
    for path in sorted(results_dir.glob("*.csv")):
        m = _RESULT_FILE.match(path.name)
        if m is None:
            continue
        df = pd.read_csv(path)
        if set(df.strategy) != {m["strategy"]} or set(df.env) != {m["env"]}:
            raise ValueError(f"{path.name}: strategy/env columns don't match the file name")
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no <strategy>_<env>.csv files in {results_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["score"] = score(df)
    return df


def score(df: pd.DataFrame) -> np.ndarray:
    """Guesses for a win; max_guesses + 1 for a loss."""
    penalty = df.env.map(MAX_GUESSES).to_numpy() + 1
    return np.where(df.won.to_numpy() == 1, df.guesses.to_numpy(), penalty)


def load_timing(timing_dir: Path) -> pd.DataFrame:
    """Move times from ``timing_dir/traces/*.jsonl``, one row per move.

    Columns: strategy, env, answer, seed, turn (1-based), move_time_s.
    """
    rows = []
    for path in sorted((timing_dir / "traces").glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                for i, t in enumerate(rec["turns"], start=1):
                    rows.append(
                        (
                            rec["strategy"],
                            rec["env"],
                            rec["answer"],
                            rec["seed"],
                            i,
                            t["move_time_s"],
                        )
                    )
    cols = ["strategy", "env", "answer", "seed", "turn", "move_time_s"]
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def cluster_bootstrap(
    values: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of ``values`` and its 95% percentile CI, resampling whole clusters.

    Each resample draws as many clusters as there are, with replacement, and
    takes the mean over all their values (a ratio of sums, so clusters of
    different sizes are weighted by size, like the plain mean).
    """
    values = np.asarray(values, dtype=float)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv).astype(float)
    n = len(sums)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    step = max(1, 4_000_000 // max(n, 1))  # resamples per block, to bound memory
    for start in range(0, n_boot, step):
        idx = rng.integers(0, n, size=(min(step, n_boot - start), n))
        means[start : start + len(idx)] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(values.mean()), float(lo), float(hi)


def paired_difference(
    a: pd.DataFrame, b: pd.DataFrame, n_boot: int = N_BOOT, column: str = "score"
) -> tuple[float, float, float]:
    """Mean of a - b in ``column`` (default: score) over the games both played, with a 95% CI."""
    cols = ["answer", "seed", column]
    m = a[cols].merge(b[cols], on=["answer", "seed"], suffixes=("_a", "_b"), validate="one_to_one")
    if m.empty:
        raise ValueError("the two runs share no (answer, seed) games")
    d = m[f"{column}_a"].to_numpy(dtype=float) - m[f"{column}_b"].to_numpy(dtype=float)
    return cluster_bootstrap(d, m.answer.to_numpy(), n_boot)


def per_answer_mean(df: pd.DataFrame) -> pd.Series:
    """Mean score per answer (over seeds)."""
    return df.groupby("answer").score.mean()


def histogram(df: pd.DataFrame, env: str) -> pd.Series:
    """Games won in 1, 2, ..., max guesses, then "lost"."""
    limit = MAX_GUESSES[env]
    won = df[df.won == 1].guesses.value_counts().reindex(range(1, limit + 1), fill_value=0)
    counts = [*won.tolist(), int((df.won == 0).sum())]
    return pd.Series(counts, index=[*map(str, range(1, limit + 1)), "lost"], name="games")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _run(df: pd.DataFrame, strategy: str, env: str) -> pd.DataFrame:
    return df.loc[(df.strategy == strategy) & (df.env == env)]


def timing_summary(timing: pd.DataFrame) -> pd.DataFrame:
    """Mean time of the opening move and of later moves, per (strategy, env)."""
    if timing.empty:
        return pd.DataFrame(columns=["strategy", "env", "games", "opening_s", "later_s"])
    g = timing.groupby(["strategy", "env"])
    out = pd.DataFrame(
        {
            "games": g.apply(lambda x: x[["answer", "seed"]].drop_duplicates().shape[0]),
            "opening_s": timing[timing.turn == 1].groupby(["strategy", "env"]).move_time_s.mean(),
            "later_s": timing[timing.turn > 1].groupby(["strategy", "env"]).move_time_s.mean(),
        }
    )
    return out.reset_index()


def summarize(
    df: pd.DataFrame,
    strategies: Iterable[str],
    timing: pd.DataFrame | None = None,
    n_boot: int = N_BOOT,
) -> pd.DataFrame:
    """E1: one row per (strategy, env) present in ``df``.

    ``diff_best`` is the paired difference to the strategy with the lowest mean
    in that environment (0 for that strategy itself).
    """
    times = timing_summary(timing) if timing is not None else None
    rows = []
    for env in MODES:
        present = [s for s in strategies if not _run(df, s, env).empty]
        if not present:
            continue
        means = {s: _run(df, s, env).score.mean() for s in present}
        best = min(present, key=lambda s: means[s])
        for s in present:
            run = _run(df, s, env)
            mean, lo, hi = cluster_bootstrap(run.score.to_numpy(), run.answer.to_numpy(), n_boot)
            won = run[run.won == 1]
            if s == best:
                d = (0.0, 0.0, 0.0)
            else:
                d = paired_difference(run, _run(df, best, env), n_boot)
            row = {
                "strategy": s,
                "env": env,
                "games": len(run),
                "wins": len(won),
                "win_rate": len(won) / len(run),
                "mean": mean,
                "ci_lo": lo,
                "ci_hi": hi,
                "mean_won": won.guesses.mean() if len(won) else np.nan,
                "max_won": int(won.guesses.max()) if len(won) else np.nan,
                "losses": len(run) - len(won),
                "best": best,
                "diff_best": d[0],
                "diff_lo": d[1],
                "diff_hi": d[2],
                "opening_s": np.nan,
                "later_s": np.nan,
            }
            if times is not None:
                t = times[(times.strategy == s) & (times.env == env)]
                if not t.empty:
                    row["opening_s"] = float(t.opening_s.iloc[0])
                    row["later_s"] = float(t.later_s.iloc[0])
            rows.append(row)
    return pd.DataFrame(rows)


def cost_of_lying(df: pd.DataFrame, strategies: Iterable[str], n_boot: int = N_BOOT):
    """E2: extra guesses in Fibble over Wordle, per strategy and liar, paired by answer.

    For each answer: mean Fibble score over its seeds minus its Wordle score.
    """
    rows = []
    for s in strategies:
        wordle = _run(df, s, "wordle")
        if wordle.empty:
            continue
        base = per_answer_mean(wordle)
        for liar in ("random", "adversarial"):
            fib = _run(df, s, liar)
            if fib.empty:
                continue
            fmean = per_answer_mean(fib)
            common = base.index.intersection(fmean.index)
            d = np.asarray(fmean[common] - base[common], dtype=float)
            mean, lo, hi = cluster_bootstrap(d, np.arange(len(d)), n_boot)
            rows.append(
                {
                    "strategy": s,
                    "liar": liar,
                    "wordle_mean": base[common].mean(),
                    "fibble_mean": fmean[common].mean(),
                    "cost": mean,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "answers": len(common),
                }
            )
    return pd.DataFrame(rows)


def beam_sweep(df: pd.DataFrame, summary_k: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """E4: one row per (k, env) with the paired difference to k = 20."""
    rows = []
    for env in ("wordle", "random", "adversarial"):
        runs = {}
        for s in df[df.env == env].strategy.unique():
            k = beam_width(s)
            if k is not None:
                runs[k] = (s, _run(df, s, env))
        if len(runs) < 2:
            continue  # only the default k was run here: nothing to sweep
        for k in sorted(runs):
            s, run = runs[k]
            mean, lo, hi = cluster_bootstrap(run.score.to_numpy(), run.answer.to_numpy(), n_boot)
            d = (np.nan, np.nan, np.nan)
            if 20 in runs and k != 20:
                d = paired_difference(run, runs[20][1], n_boot)
            elif k == 20:
                d = (0.0, 0.0, 0.0)
            t = summary_k[(summary_k.strategy == s) & (summary_k.env == env)]
            rows.append(
                {
                    "k": k,
                    "env": env,
                    "strategy": s,
                    "games": len(run),
                    "win_rate": run.won.mean(),
                    "mean": mean,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "diff_k20": d[0],
                    "diff_lo": d[1],
                    "diff_hi": d[2],
                    "opening_s": t.opening_s.iloc[0] if not t.empty else np.nan,
                    "later_s": t.later_s.iloc[0] if not t.empty else np.nan,
                }
            )
    return pd.DataFrame(rows)


WORDLE_OPTIMUM = 7920
"""Fewest total guesses any strategy needs over the 2,315 answers in Wordle's normal
mode with the full guess list (a mean of 3.4212). The search is exhaustive, so this is
a proven optimum, found independently by Alex Selby and by Bertsimas & Paskov (2022).
"""


def wordle_check(df: pd.DataFrame, strategies: Iterable[str]) -> pd.DataFrame:
    """Sanity check: Wordle total guesses of each strategy vs the proven optimum.

    Only strategies with exactly one game per answer in the standard list are
    included, because the optimum is a total over that list.
    """
    rows = []
    for s in strategies:
        run = _run(df, s, "wordle")
        if len(run) != 2315 or run.answer.nunique() != 2315:
            continue
        total = int(run.score.sum())
        rows.append(
            {
                "Strategy": label(s),
                "Total guesses": total,
                "Mean": f"{total / 2315:.4f}",
                "Above optimum": f"+{total - WORDLE_OPTIMUM} (+{(total - WORDLE_OPTIMUM) / 2315:.4f})",
                "Gap": f"{100 * (total - WORDLE_OPTIMUM) / WORDLE_OPTIMUM:.2f}%",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def fmt_ci(mean: float, lo: float, hi: float, signed: bool = False) -> str:
    """ "mean [lo, hi]" to 3 decimals; ``signed`` adds a + to positive values."""
    if np.isnan(mean):
        return "–"
    f = "{:+.3f}" if signed else "{:.3f}"
    return f"{f.format(mean)} [{f.format(lo)}, {f.format(hi)}]"


def fmt_time(seconds: float) -> str:
    """A duration in µs, ms or s, with 2-3 significant figures; NaN shows as "–"."""
    if seconds is None or np.isnan(seconds):
        return "–"
    if seconds < 0.001:
        return f"{1e6 * seconds:.0f} µs"
    if seconds < 1:
        return f"{1000 * seconds:.0f} ms" if seconds >= 0.0095 else f"{1000 * seconds:.1f} ms"
    return f"{seconds:.1f} s"


def markdown_table(df: pd.DataFrame) -> str:
    """A DataFrame as a GitHub-flavoured Markdown table (values printed as they are).

    A "|" inside a cell (as in |B|) is escaped so it doesn't split the cell.
    """

    def cell(v: object) -> str:
        return str(v).replace("|", "\\|")

    cols = [cell(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def e1_table(summary: pd.DataFrame, env: str) -> pd.DataFrame:
    """E1: the report table for one environment, from ``summarize``."""
    rows = []
    for r in summary.loc[summary.env == env].to_dict("records"):
        rows.append(
            {
                "Strategy": label(r["strategy"]),
                "Win %": f"{100 * r['win_rate']:.2f}",
                "Mean guesses [95% CI]": fmt_ci(r["mean"], r["ci_lo"], r["ci_hi"]),
                "Mean when won": f"{r['mean_won']:.3f}",
                "Worst win": "–" if np.isnan(r["max_won"]) else int(r["max_won"]),
                "Losses": r["losses"],
                "Δ vs best [95% CI]": "best"
                if r["strategy"] == r["best"]
                else fmt_ci(r["diff_best"], r["diff_lo"], r["diff_hi"], signed=True),
                "Opening move": fmt_time(r["opening_s"]),
                "Later moves": fmt_time(r["later_s"]),
            }
        )
    return pd.DataFrame(rows)


def e2_table(cost: pd.DataFrame) -> pd.DataFrame:
    """E2: Wordle mean plus the paired cost of each liar, from ``cost_of_lying``."""
    rows = []
    for s, grp in cost.groupby("strategy", sort=False):
        row = {"Strategy": label(str(s)), "Wordle": f"{grp.wordle_mean.iloc[0]:.3f}"}
        for liar in ("random", "adversarial"):
            g = grp[grp.liar == liar]
            name = f"{liar.capitalize()} liar: cost [95% CI]"
            row[name] = (
                "–" if g.empty else fmt_ci(g.cost.iloc[0], g.ci_lo.iloc[0], g.ci_hi.iloc[0], True)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def e3_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Cross-play: each strategy against the liar it models and the one it doesn't."""
    rows = []
    for s in summary.strategy.unique():
        row = {"Strategy": label(s), "Models": LIAR_MODEL.get(s, "–")}
        for env in ("random", "adversarial"):
            r = summary[(summary.strategy == s) & (summary.env == env)]
            if r.empty:
                row[f"{env}: win %"] = row[f"{env}: mean"] = row[f"{env}: regret"] = "–"
                continue
            r = r.iloc[0]
            ranks = summary.loc[summary.env == env].sort_values(by="mean").strategy.tolist()
            row[f"{env}: win %"] = f"{100 * r.win_rate:.2f}"
            row[f"{env}: mean"] = f"{r['mean']:.3f} (#{ranks.index(s) + 1})"
            row[f"{env}: regret"] = (
                "best" if s == r.best else fmt_ci(r.diff_best, r.diff_lo, r.diff_hi, True)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def e4_table(sweep: pd.DataFrame) -> pd.DataFrame:
    """E4: one row per (environment, k), from ``beam_sweep``."""
    rows = []
    for r in sweep.to_dict("records"):
        rows.append(
            {
                "Env": ENV_LABELS[r["env"]],
                "k": r["k"],
                "Win %": f"{100 * r['win_rate']:.2f}",
                "Mean guesses [95% CI]": fmt_ci(r["mean"], r["ci_lo"], r["ci_hi"]),
                "Δ vs k=20 [95% CI]": "–"
                if r["k"] == 20
                else fmt_ci(r["diff_k20"], r["diff_lo"], r["diff_hi"], signed=True),
                "Opening move": fmt_time(r["opening_s"]),
                "Later moves": fmt_time(r["later_s"]),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Example games (qualitative results)
# ---------------------------------------------------------------------------


def openings(strategies: Iterable[str], matrix: np.ndarray, words) -> pd.DataFrame:
    """Each strategy's first guess in Wordle and in Fibble (both liars share it)."""
    from fibble.belief import Belief
    from fibble.env import AgentView
    from fibble.strategies import make_strategy

    rows = []
    for s in strategies:
        row = {"Strategy": label(s)}
        for lying, name in ((False, "Wordle"), (True, "Fibble")):
            if s == "s1":
                row[name] = "random from B"
                continue
            k = beam_width(s)
            strat = make_strategy("s4", matrix, k=k) if k is not None else make_strategy(s, matrix)
            view = AgentView(Belief.initial(matrix, lying), (), 8, np.random.default_rng(0))
            row[name] = words.guesses[strat.choose(view)].upper()
        rows.append(row)
    return pd.DataFrame(rows)


def exploited_answers(df: pd.DataFrame, victim: str = "s2", n: int = 2) -> list[str]:
    """Answers the adversarial liar beats ``victim`` on but S5 still wins."""
    v = _run(df, victim, "adversarial").set_index("answer").won
    m = _run(df, "s5", "adversarial").set_index("answer").won
    both = v.index.intersection(m.index)
    picked = [a for a in sorted(both) if v[a] == 0 and m[a] == 1]
    return picked[:n]


def _play(strategy: str, matrix: np.ndarray, words, answer: str, env: str, seed: int = 0):
    from fibble.env import play_game
    from fibble.strategies import make_strategy

    k = beam_width(strategy)
    strat = make_strategy("s4", matrix, k=k) if k is not None else make_strategy(strategy, matrix)
    return play_game(strat, matrix, words.index_of(answer), env, seed)


def example_traces(
    df: pd.DataFrame, strategies: Iterable[str], example_answer: str, seed: int = 0
) -> str:
    """Markdown with the openings and annotated example games."""
    from fibble.matrix import load_pattern_matrix
    from fibble.traces import format_annotated
    from fibble.words import load_words

    words = load_words()
    matrix = load_pattern_matrix(words)
    strategies = list(strategies)
    out = [
        "# Example games",
        "",
        "## Opening guesses",
        "",
        markdown_table(openings(strategies, matrix, words)),
        "",
    ]

    out += [
        f"## One answer, every strategy: {example_answer.upper()} vs the random liar (seed {seed})",
        "",
        "The lie on a row is *caught* once every candidate left agrees on which tile lied.",
        "",
    ]
    for s in strategies:
        if s == "s1":
            continue
        rec = _play(s, matrix, words, example_answer, "random", seed)
        out += ["```", format_annotated(rec, words, matrix), "```", ""]

    victims = [s for s in ("s2", "s3", "s4-p100") if s in strategies]
    for victim in victims[:1]:
        answers = exploited_answers(df, victim)
        if not answers:
            continue
        out += [
            f"## The adversarial liar beats {label(victim)}, but not S5",
            "",
            (
                f"Answers where {label(victim)} lost to the adversarial liar and S5 won: "
                f"{', '.join(a.upper() for a in answers)}."
            ),
            "",
        ]
        for a in answers:
            for s in (victim, "s5"):
                rec = _play(s, matrix, words, a, "adversarial")
                out += ["```", format_annotated(rec, words, matrix), "```", ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Everything at once
# ---------------------------------------------------------------------------


class Report:
    """Builds summary.md; every table also goes to ``tex/<name>.tex`` as booktabs."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.md: list[str] = []
        self.figures: list[Path] = []

    def lines(self, *lines: str) -> None:
        """Append Markdown lines."""
        self.md.extend(lines)

    def table(self, name: str, df: pd.DataFrame) -> None:
        """Append ``df`` as a Markdown table and write it as ``tex/<name>.tex``."""
        from fibble.latex import write_booktabs

        write_booktabs(df, self.out_dir / "tex" / f"{name}.tex")
        self.md += ["", markdown_table(df)]

    def write(self) -> Path:
        """Write summary.md (with the figures listed at the end) and return its path."""
        md = [*self.md, "", "## Figures", ""]
        md += [f"![{p.stem}]({p.name})" for p in self.figures]
        path = self.out_dir / "summary.md"
        path.write_text("\n".join(md) + "\n", encoding="utf-8")
        return path


def run_analysis(
    results_dir: Path = RESULTS_DIR,
    out_dir: Path | None = None,
    n_boot: int = N_BOOT,
    traces: bool = True,
    example_answer: str = "crane",
    extras: bool = True,
) -> Path:
    """Write every table (Markdown, CSV, LaTeX), figure (PNG, PDF) and example trace.

    ``extras`` adds the deeper analyses of ``fibble.diagnostics`` (these need the
    pattern matrix and, for some sections, full traces). Returns summary.md.
    """
    from fibble import diagnostics, plots

    out_dir = out_dir or results_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_results(results_dir)
    timing = load_timing(results_dir / "timing")
    strategies = [s for s in MAIN_STRATEGIES if (df.strategy == s).any()]

    summary = summarize(df, strategies, timing, n_boot)
    cost = cost_of_lying(df, strategies, n_boot)
    sweep = beam_sweep(df, timing_summary(timing), n_boot)
    hists = pd.concat(
        [
            histogram(_run(df, s, env), env)
            .rename_axis("bucket")
            .reset_index()
            .assign(strategy=s, env=env)
            for env in MODES
            for s in strategies
            if not _run(df, s, env).empty
        ],
        ignore_index=True,
    )

    summary.to_csv(out_dir / "e1_summary.csv", index=False)
    cost.to_csv(out_dir / "e2_cost_of_lying.csv", index=False)
    sweep.to_csv(out_dir / "e4_beam_sweep.csv", index=False)
    hists.to_csv(out_dir / "histograms.csv", index=False)
    timing_summary(timing).to_csv(out_dir / "timing.csv", index=False)

    rep = Report(out_dir)
    rep.figures += [
        plots.means_with_ci(summary, out_dir / "e1_means.png"),
        plots.guess_histograms(df, strategies, out_dir / "histograms.png"),
    ]
    if not cost.empty:
        rep.figures.append(plots.cost_of_lying(cost, out_dir / "e2_cost_of_lying.png"))
    if not sweep.empty:
        rep.figures.append(plots.beam_sweep(sweep, out_dir / "e4_beam_sweep.png"))

    rep.lines(
        "# Results",
        "",
        "Mean guesses count a loss as the guess limit + 1 (7 in Wordle, 9 in Fibble).",
        "95% CIs are bootstraps over answers; Δ columns are paired differences.",
        (
            "Move times come from single-worker, no-cache runs on a sample of answers "
            '(results/timing); "–" means no timing run.'
        ),
        "Every table is also in tex/ as a LaTeX booktabs tabular; every figure also as a PDF.",
        "",
        "## E1: strategy comparison",
    )
    for env in MODES:
        if (summary.env == env).any():
            rep.lines("", f"### {ENV_LABELS[env]}")
            rep.table(f"e1_{env}", e1_table(summary, env))
    if not cost.empty:
        rep.lines("", "## E2: cost of lying (Fibble minus Wordle, paired by answer)")
        rep.table("e2_cost_of_lying", e2_table(cost))
    rep.lines(
        "",
        "## E3: robustness (cross-play)",
        "",
        "Regret is the paired difference in mean guesses to the best strategy for that liar.",
    )
    rep.table("e3_cross_play", e3_table(summary))
    if not sweep.empty:
        rep.lines("", "## E4: S4 beam width")
        rep.table("e4_beam_sweep", e4_table(sweep))
    check = wordle_check(df, strategies)
    if not check.empty:
        check.to_csv(out_dir / "wordle_check.csv", index=False)
        rep.lines(
            "",
            "## Sanity check: Wordle vs the proven optimum",
            "",
            (
                f"The best possible Wordle strategy needs {WORDLE_OPTIMUM} guesses in total over the "
                f"2,315 answers (mean {WORDLE_OPTIMUM / 2315:.4f}) [1, 2]."
            ),
        )
        rep.table("wordle_check", check)
    if extras:
        diagnostics.write_sections(rep, df, summary, strategies, results_dir, n_boot)
    rep.lines(
        "",
        "## References",
        "",
        '1. A. Selby, "The best strategies for Wordle", 2022. '
        "https://sonorouschocolate.com/notes/index.php/The_best_strategies_for_Wordle",
        '2. D. Bertsimas and A. Paskov, "An Exact Solution to Wordle", '
        "*Operations Research* 73(3):1384–1394, 2025. https://doi.org/10.1287/opre.2022.0434",
    )
    path = rep.write()

    if traces:
        (out_dir / "traces.md").write_text(
            example_traces(df, strategies, example_answer) + "\n", encoding="utf-8"
        )
    return path

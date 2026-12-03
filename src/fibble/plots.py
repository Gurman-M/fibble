"""Report figures (static PNGs) for the analysis tables.

Figures are built with ``matplotlib.figure.Figure`` rather than pyplot, so no
GUI backend is involved and nothing global is switched.

Identity is carried by axis labels wherever possible, so most charts use one
colour. Where two series share an axis (E2), they use the first two slots of a
colour-blind-checked categorical palette and get a legend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from fibble.analysis import ENV_LABELS, histogram, label
from fibble.env import MAX_GUESSES, MODES

SERIES = ("#257de0", "#f47230")  # categorical slots 1 and 2
MUTED = "#9c9c9c"  # losses: de-emphasised, named on the axis
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

_STYLE: dict[Any, Any] = {
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlecolor": TEXT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
}


def _figure(rows: int, cols: int, size: tuple[float, float], **kw):
    fig = Figure(figsize=size)
    return fig, fig.subplots(rows, cols, squeeze=False, **kw)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def means_with_ci(summary: pd.DataFrame, path: Path, off_scale: tuple[str, ...] = ("s1",)) -> Path:
    """E1: mean guesses with 95% CIs, one panel per environment.

    The ``off_scale`` baselines (S1) are far worse than the rest and would squash
    the differences that matter, so they are left out of the plot and their
    means are printed under the panel title instead.
    """
    envs = [e for e in MODES if (summary.env == e).any()]
    with matplotlib.rc_context(_STYLE):
        fig, axes = _figure(1, len(envs), (3.1 * len(envs), 2.5))
        for ax, env in zip(axes[0], envs, strict=True):
            rows = summary.loc[summary.env == env]
            skipped = rows.loc[rows.strategy.isin(off_scale)]
            s = rows.loc[~rows.strategy.isin(off_scale)].iloc[::-1]  # first strategy at the top
            y = np.arange(len(s))
            err = np.vstack([s["mean"] - s.ci_lo, s.ci_hi - s["mean"]])
            ax.errorbar(s["mean"], y, xerr=err, fmt="o", color=SERIES[0], ms=5, lw=1.5, capsize=0)
            ax.set_yticks(y, [label(x) for x in s.strategy])
            ax.grid(axis="y", visible=False)
            title = ENV_LABELS[env]
            if not skipped.empty:
                notes = ", ".join(
                    f"{label(r['strategy'])} {r['mean']:.2f}" for r in skipped.to_dict("records")
                )
                title += f"\n(off scale: {notes})"
            ax.set_title(title, loc="left")
            ax.set_xlabel("mean guesses (loss = limit + 1)")
            for hi, mean, yi in zip(s.ci_hi, s["mean"], y, strict=True):
                ax.annotate(
                    f"{mean:.3f}",
                    (hi, yi),
                    xytext=(5, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=7.5,
                    color=TEXT_2,
                )
            lo, hi = s.ci_lo.min(), s.ci_hi.max()
            ax.set_xlim(lo - 0.15 * (hi - lo), hi + 0.45 * (hi - lo))  # room for the labels
            ax.margins(y=0.15)
        fig.tight_layout()
        return _save(fig, path)


def guess_histograms(df: pd.DataFrame, strategies: list[str], path: Path) -> Path:
    """Share of games won in n guesses (and lost), strategies x environments."""
    envs = [e for e in MODES if (df.env == e).any()]
    with matplotlib.rc_context(_STYLE):
        size = (1.9 * len(strategies), 1.6 * len(envs))
        fig, axes = _figure(len(envs), len(strategies), size, sharey="row")
        for i, env in enumerate(envs):
            for j, s in enumerate(strategies):
                ax = axes[i][j]
                run = df.loc[(df.strategy == s) & (df.env == env)]
                if run.empty:
                    ax.set_visible(False)
                    continue
                h = histogram(run, env)
                share = 100 * h / h.sum()
                colours = [SERIES[0]] * MAX_GUESSES[env] + [MUTED]
                ax.bar(range(len(share)), share, width=0.75, color=colours)
                ax.set_xticks(range(len(share)), [*h.index[:-1], "L"], fontsize=7)
                ax.grid(axis="x", visible=False)
                ax.text(
                    0.03,
                    0.95,
                    f"mean {run.score.mean():.2f}",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7,
                    color=TEXT_2,
                )
                if i == 0:
                    ax.set_title(label(s), fontsize=8.5)
                if j == 0:
                    ax.set_ylabel(f"{ENV_LABELS[env]}\n% of games", fontsize=7.5)
        fig.supxlabel("guesses to win (L = lost)", fontsize=8, color=TEXT_2)
        fig.tight_layout()
        return _save(fig, path)


def cost_of_lying(cost: pd.DataFrame, path: Path) -> Path:
    """E2: extra guesses over Wordle, per strategy, for each liar."""
    strategies = list(dict.fromkeys(cost.strategy))
    with matplotlib.rc_context(_STYLE):
        fig, axes = _figure(1, 1, (5.2, 0.45 * len(strategies) + 0.9))
        ax = axes[0][0]
        y = np.arange(len(strategies))[::-1]
        for (liar, offset), colour in zip(
            (("random", 0.13), ("adversarial", -0.13)), SERIES, strict=True
        ):
            c = cost[cost.liar == liar].set_index("strategy").reindex(strategies)
            err = np.vstack([c.cost - c.ci_lo, c.ci_hi - c.cost])
            ax.errorbar(
                c.cost,
                y + offset,
                xerr=err,
                fmt="o",
                ms=5,
                lw=1.5,
                color=colour,
                capsize=0,
                label=f"{liar} liar",
            )
        ax.set_yticks(y, [label(s) for s in strategies])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("extra mean guesses over Wordle (paired by answer)")
        ax.set_title("Cost of lying", loc="left")
        ax.legend(loc="center", fontsize=8)  # the gap between the two clusters
        fig.tight_layout()
        return _save(fig, path)


def beam_sweep(sweep: pd.DataFrame, path: Path) -> Path:
    """E4: paired change in mean guesses vs k = 20, and time per move, against beam width.

    The paired difference is plotted rather than the mean itself: the CI of a
    mean mostly reflects how answers differ from each other, which hides the
    small but consistent effect of k.
    """
    envs = [e for e in ("wordle", "random") if (sweep.env == e).any()]
    has_time = sweep.later_s.notna().any()
    with matplotlib.rc_context(_STYLE):
        fig, axes = _figure(1, 1 + int(has_time), (3.4 * (1 + int(has_time)), 2.6))
        ax = axes[0][0]
        ax.axhline(0, color=TEXT_2, lw=0.8)
        for env, colour, dx in zip(envs, SERIES, (0.97, 1.03), strict=False):
            s = sweep[sweep.env == env].copy()
            s.loc[s.k == 20, ["diff_k20", "diff_lo", "diff_hi"]] = 0.0
            err = np.vstack([s.diff_k20 - s.diff_lo, s.diff_hi - s.diff_k20])
            ax.errorbar(
                s.k * dx,
                s.diff_k20,
                yerr=err,
                fmt="-o",
                ms=5,
                lw=1.5,
                color=colour,
                capsize=0,
                label=ENV_LABELS[env],
            )
        ax.set_ylabel("Δ mean guesses vs k = 20 (paired)")
        ax.set_title("Guesses", loc="left")
        ax.legend(fontsize=7.5, loc="upper right")
        if has_time:
            ax = axes[0][1]
            for env, colour in zip(envs, SERIES, strict=False):
                s = sweep[(sweep.env == env) & sweep.later_s.notna()]
                ax.plot(s.k, s.later_s, "-o", ms=5, lw=1.5, color=colour, label=ENV_LABELS[env])
            ax.set_ylim(bottom=0)
            ax.set_ylabel("seconds per move")
            ax.set_title("Time per move after the opening (1 worker, no cache)", loc="left")
            ax.legend(fontsize=7.5, loc="upper left")
        for ax in axes[0]:
            ax.set_xscale("log", base=2)
            ks = sorted(sweep.k.unique())
            ax.set_xticks(ks, [str(k) for k in ks])
            ax.minorticks_off()
            ax.set_xlabel("beam width k")
        fig.tight_layout()
        return _save(fig, path)

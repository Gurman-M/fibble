"""Report figures, each saved as a PNG (for summary.md) and a vector PDF (for LaTeX).

Figures are built with ``matplotlib.figure.Figure`` rather than pyplot, so no
GUI backend is involved and nothing global is switched.

Sizes are the size on the page: 6.5 in wide (the text width) or 3.2 in for a
small figure, with no text below 8 pt at that size. Include them at their
natural width (``\\includegraphics{...}`` with no scaling) to keep that.

Every strategy has one colour and one marker in every figure (``STRATEGY_STYLE``).
S3, S4 and S5 take the three palette slots that stay distinct for every pair
under colour-vision deficiency; S2 takes the yellow slot, which was checked
against each of them; S1, the baseline, is grey. The markers differ too, so
identity never rests on colour alone. Figures without strategies (h(|B|)) use
neutral inks and line styles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from fibble.analysis import histogram, label
from fibble.env import MAX_GUESSES, MODES

FULL_WIDTH = 6.5
SMALL_WIDTH = 3.2

STRATEGY_STYLE = {  # colour, marker
    "s1": ("#6f6f6f", "x"),
    "s2": ("#f2a600", "s"),
    "s3": ("#00b894", "^"),
    "s4": ("#f47230", "D"),
    "s5": ("#257de0", "o"),
}
LOSS = "#cfcfcf"  # lost games: de-emphasised, named "L" on the axis
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
ENV_SHORT = {"wordle": "Wordle", "random": "Random liar", "adversarial": "Adversarial liar"}

_STYLE: dict[Any, Any] = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 8,
    "figure.labelsize": 8,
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
    "lines.linewidth": 1.5,
    "lines.markersize": 4.5,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,  # embed TrueType, so text stays text in the PDF
}


def style(strategy: str) -> tuple[str, str]:
    """(colour, marker) of a strategy; every S4 variant shares S4's."""
    base = "s4" if strategy.startswith("s4") else strategy
    return STRATEGY_STYLE.get(base, (TEXT_2, "o"))


def _figure(rows: int, cols: int, size: tuple[float, float], **kw):
    fig = Figure(figsize=size, layout="constrained")
    return fig, fig.subplots(rows, cols, squeeze=False, **kw)


def _save(fig: Figure, path: Path) -> Path:
    """Save ``path`` (PNG) and the same figure as a PDF next to it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})  # reproducible bytes
    return path


def _annotate(ax, text: str, xy: tuple[float, float], dx: float = 4) -> None:
    ax.annotate(
        text, xy, xytext=(dx, 0), textcoords="offset points", ha="left", va="center", color=TEXT_2
    )


def means_with_ci(summary: pd.DataFrame, path: Path, off_scale: tuple[str, ...] = ("s1",)) -> Path:
    """E1: mean guesses with 95% CIs, one panel per environment.

    The ``off_scale`` baselines (S1) are far worse than the rest and would squash
    the differences that matter, so they are left out of the plot and their
    means are printed under the panel title instead.
    """
    envs = [e for e in MODES if (summary.env == e).any()]
    with matplotlib.rc_context(_STYLE):
        fig, axes = _figure(1, len(envs), (FULL_WIDTH, 2.2), sharey=True)
        for ax, env in zip(axes[0], envs, strict=True):
            rows = summary.loc[summary.env == env]
            skipped = rows.loc[rows.strategy.isin(off_scale)]
            s = rows.loc[~rows.strategy.isin(off_scale)].iloc[::-1]  # first strategy at the top
            for yi, r in enumerate(s.to_dict("records")):
                colour, marker = style(r["strategy"])
                ax.errorbar(
                    r["mean"],
                    yi,
                    xerr=[[r["mean"] - r["ci_lo"]], [r["ci_hi"] - r["mean"]]],
                    fmt=marker,
                    color=colour,
                    capsize=0,
                )
                _annotate(ax, f"{r['mean']:.3f}", (r["ci_hi"], yi))
            ax.set_yticks(range(len(s)), [label(x) for x in s.strategy])
            ax.grid(axis="y", visible=False)
            title = ENV_SHORT[env]
            if not skipped.empty:
                notes = ", ".join(
                    f"{label(r['strategy']).split()[0]} {r['mean']:.2f}"
                    for r in skipped.to_dict("records")
                )
                title += f"\n(off scale: {notes})"
            ax.set_title(title, loc="left")
            lo, hi = s.ci_lo.min(), s.ci_hi.max()
            ax.set_xlim(lo - 0.1 * (hi - lo), hi + 0.55 * (hi - lo))  # room for the labels
            ax.margins(y=0.15)
        fig.supxlabel("mean guesses (a loss counts as limit + 1)", color=TEXT_2)
        return _save(fig, path)


def guess_histograms(df: pd.DataFrame, strategies: list[str], path: Path) -> Path:
    """Share of games won in n guesses (and lost), environments x strategies."""
    envs = [e for e in MODES if (df.env == e).any()]
    with matplotlib.rc_context(_STYLE):
        size = (FULL_WIDTH, 1.25 * len(envs) + 0.45)
        fig, axes = _figure(len(envs), len(strategies), size, sharey="row")
        for i, env in enumerate(envs):
            top = 0.0
            for j, s in enumerate(strategies):
                ax = axes[i][j]
                run = df.loc[(df.strategy == s) & (df.env == env)]
                if run.empty:
                    ax.set_visible(False)
                    continue
                h = histogram(run, env)
                share = 100 * h / h.sum()
                colours = [style(s)[0]] * MAX_GUESSES[env] + [LOSS]
                ax.bar(range(len(share)), share, width=0.75, color=colours)
                top = max(top, float(share.max()))
                ax.set_xticks(range(len(share)), [*h.index[:-1], "L"])
                ax.grid(axis="x", visible=False)
                ax.text(
                    0.03,
                    0.97,
                    f"mean {run.score.mean():.2f}",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    color=TEXT_2,
                )
                if i == 0:
                    name, _, rest = label(s).partition(" ")
                    ax.set_title(f"{name}\n{rest}")
                if j == 0:
                    ax.set_ylabel(f"{ENV_SHORT[env]}\n% of games")
            axes[i][0].set_ylim(0, 1.3 * top)  # headroom for the "mean" label
        fig.supxlabel("guesses to win (L = lost)", color=TEXT_2)
        return _save(fig, path)


def cost_of_lying(cost: pd.DataFrame, path: Path) -> Path:
    """E2: extra guesses over Wordle, per strategy, one panel per liar."""
    strategies = list(dict.fromkeys(cost.strategy))
    liars = [x for x in ("random", "adversarial") if (cost.liar == x).any()]
    with matplotlib.rc_context(_STYLE):
        fig, axes = _figure(1, len(liars), (FULL_WIDTH, 0.3 * len(strategies) + 0.8), sharey=True)
        y = np.arange(len(strategies))[::-1]
        for ax, liar in zip(axes[0], liars, strict=True):
            c = cost[cost.liar == liar].set_index("strategy").reindex(strategies)
            for yi, s in zip(y, strategies, strict=True):
                r = c.loc[s]
                colour, marker = style(s)
                ax.errorbar(
                    r.cost,
                    yi,
                    xerr=[[r.cost - r.ci_lo], [r.ci_hi - r.cost]],
                    fmt=marker,
                    color=colour,
                    capsize=0,
                )
                _annotate(ax, f"+{r.cost:.2f}", (r.ci_hi, yi))
            ax.set_yticks(y, [label(s) for s in strategies])
            ax.grid(axis="y", visible=False)
            ax.set_title(ENV_SHORT[liar], loc="left")
            lo, hi = c.ci_lo.min(), c.ci_hi.max()
            ax.set_xlim(lo - 0.1 * (hi - lo), hi + 0.35 * (hi - lo))
            ax.margins(y=0.15)
        fig.supxlabel("extra mean guesses over Wordle (paired by answer)", color=TEXT_2)
        return _save(fig, path)


def beam_sweep(sweep: pd.DataFrame, path: Path) -> Path:
    """E4: paired change in mean guesses vs k = 20, and time per move, against beam width.

    The paired difference is plotted rather than the mean itself: the CI of a
    mean mostly reflects how answers differ from each other, which hides the
    small but consistent effect of k. All lines are S4, so they share S4's
    colour; the environment is the line style.
    """
    envs = [e for e in ("wordle", "random") if (sweep.env == e).any()]
    has_time = sweep.later_s.notna().any()
    colour, marker = style("s4")
    lines = {"random": ("-", colour), "wordle": ("--", "white")}  # style, marker face
    with matplotlib.rc_context(_STYLE):
        fig, axes = _figure(1, 1 + int(has_time), (FULL_WIDTH if has_time else SMALL_WIDTH, 2.2))
        ax = axes[0][0]
        ax.axhline(0, color=TEXT_2, lw=0.8)
        for env, dx in zip(envs, (0.97, 1.03), strict=False):
            s = sweep[sweep.env == env].copy()
            s.loc[s.k == 20, ["diff_k20", "diff_lo", "diff_hi"]] = 0.0
            err = np.vstack([s.diff_k20 - s.diff_lo, s.diff_hi - s.diff_k20])
            ls, face = lines[env]
            ax.errorbar(
                s.k * dx,
                s.diff_k20,
                yerr=err,
                fmt=marker,
                ls=ls,
                color=colour,
                mfc=face,
                capsize=0,
                label=ENV_SHORT[env],
            )
        ax.set_ylabel("Δ mean guesses vs k = 20")
        ax.set_title("Guesses (paired, 95% CI)", loc="left")
        ax.legend(loc="upper right")
        if has_time:
            ax = axes[0][1]
            for env in envs:
                s = sweep[(sweep.env == env) & sweep.later_s.notna()]
                ls, face = lines[env]
                ax.plot(
                    s.k,
                    s.later_s,
                    marker=marker,
                    ls=ls,
                    color=colour,
                    mfc=face,
                    label=ENV_SHORT[env],
                )
            ax.set_ylim(bottom=0)
            ax.set_ylabel("seconds per move")
            ax.set_title("Time per move after the opening", loc="left")
            ax.legend(loc="upper left")
        for ax in axes[0]:
            ax.set_xscale("log", base=2)
            ks = sorted(sweep.k.unique())
            ax.set_xticks(ks, [str(k) for k in ks])
            ax.minorticks_off()
            ax.set_xlabel("beam width k")
        return _save(fig, path)


def b_trajectory(
    traj: pd.DataFrame, strategies: list[str], path: Path, min_games: int = 20
) -> Path:
    """|B| at the start of each turn (geometric mean over games still going), per env.

    Turns reached by fewer than ``min_games`` games of a run are not drawn.
    """
    envs = [e for e in MODES if (traj.env == e).any()]
    with matplotlib.rc_context(_STYLE):
        fig, axes = _figure(1, len(envs), (FULL_WIDTH, 2.4), sharey=True)
        for ax, env in zip(axes[0], envs, strict=True):
            for s in strategies:
                t = traj.loc[(traj.strategy == s) & (traj.env == env) & (traj.games >= min_games)]
                if t.empty:
                    continue
                colour, marker = style(s)
                ax.plot(t.turn, t.geo_mean, marker=marker, color=colour, label=label(s))
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_title(ENV_SHORT[env], loc="left")
            ax.set_xticks(range(1, MAX_GUESSES[env] + 1))
            ax.minorticks_off()
            ax.set_xlabel("turn")
            ax.grid(axis="x", visible=False)
        axes[0][0].set_ylabel("|B| at the start of the turn\n(geometric mean)")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3)

        return _save(fig, path)


def heuristic_curves(curves: dict[str, Any], path: Path) -> Path:
    """S4's fitted h(|B|) for Wordle and Fibble: knots and the interpolated curve.

    ``curves`` maps a name ("Wordle", "Fibble") to a ``Heuristic``.
    """
    inks = {"Fibble": (TEXT, "-", "o"), "Wordle": ("#8a8a8a", "--", "s")}
    with matplotlib.rc_context(_STYLE):
        fig, axes = _figure(1, 1, (SMALL_WIDTH, 2.4))
        ax = axes[0][0]
        handles = []
        for name, h in curves.items():
            ink, ls, marker = inks.get(name, (TEXT_2, "-", "o"))
            x = np.geomspace(1, h.n[-1], 300)
            ax.plot(x, h(x), ls=ls, color=ink, lw=1.2)
            ax.plot(h.n, h.h, marker, color=ink, mfc="white", ms=3.5, ls="none")
            handles.append(
                Line2D([], [], ls=ls, color=ink, marker=marker, mfc="white", ms=3.5, label=name)
            )
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("|B| at the start of a turn (log scale)")
        ax.set_ylabel("h(|B|): expected guesses to finish")
        ax.legend(
            handles=handles, loc="upper left", title="markers: fitted knots", title_fontsize=8
        )
        return _save(fig, path)

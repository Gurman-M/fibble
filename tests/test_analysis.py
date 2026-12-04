import json

import numpy as np
import pandas as pd
import pytest

from fibble.analysis import (
    beam_sweep,
    beam_width,
    cluster_bootstrap,
    cost_of_lying,
    e1_table,
    e3_table,
    fmt_time,
    histogram,
    load_results,
    load_timing,
    paired_difference,
    run_analysis,
    score,
    summarize,
    timing_summary,
    wordle_check,
)

ANSWERS = [f"w{i:03d}" for i in range(40)]


def _write_run(dirpath, strategy, env, guesses, won=None, seeds=(0,), name=None):
    rows = []
    for seed in seeds:
        for i, a in enumerate(ANSWERS):
            g = guesses(i, seed)
            w = 1 if won is None else won(i, seed)
            rows.append([strategy, env, a, seed, w, g, 0.001])
    df = pd.DataFrame(
        rows, columns=["strategy", "env", "answer", "seed", "won", "guesses", "mean_move_time_s"]
    )
    df.to_csv(dirpath / (name or f"{strategy}_{env}.csv"), index=False)
    return df


@pytest.fixture
def results(tmp_path):
    """A small fake results folder: two strategies, three envs, an S4 beam sweep."""
    for s, extra in (("s2", 0), ("s5", 1)):
        _write_run(tmp_path, s, "wordle", lambda i, _s, e=extra: 3 + (i + e) % 2)
        _write_run(
            tmp_path, s, "random", lambda i, sd, e=extra: 4 + (i + sd + e) % 3, seeds=range(5)
        )
        _write_run(
            tmp_path,
            s,
            "adversarial",
            lambda i, _s, e=extra: 8 if i % 10 == 0 else 6 + e,
            won=lambda i, _s, e=extra: int(not (i % 10 == 0 and e == 0)),  # s2 loses 4 games
        )
    for k, name in ((5, "s4-k5-p100"), (20, "s4-p100"), (40, "s4-k40-p100")):
        _write_run(
            tmp_path, name, "random", lambda i, sd, k=k: 4 + (i + sd) % 2 + (k == 5), seeds=range(5)
        )
        _write_run(tmp_path, name, "wordle", lambda i, _s: 3 + i % 2)
    # A subset run that must be ignored.
    _write_run(tmp_path, "s2", "random", lambda i, _s: 1, name="s2_random_seeds0_limit10.csv")
    return tmp_path


def test_load_results_reads_only_full_runs(results):
    df = load_results(results)
    assert set(df.strategy) == {"s2", "s5", "s4-k5-p100", "s4-p100", "s4-k40-p100"}
    assert len(df[(df.strategy == "s2") & (df.env == "random")]) == 5 * len(ANSWERS)
    assert (df.guesses > 1).all()  # the limit10 file (all 1s) was skipped


def test_load_results_rejects_mismatched_file(tmp_path):
    _write_run(tmp_path, "s2", "random", lambda i, _s: 4, name="s3_random.csv")
    with pytest.raises(ValueError, match="don't match"):
        load_results(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path / "empty")


def test_loss_scores_limit_plus_one():
    df = pd.DataFrame(
        {
            "env": ["wordle", "random", "adversarial", "random"],
            "won": [0, 0, 0, 1],
            "guesses": [6, 8, 8, 5],
        }
    )
    assert score(df).tolist() == [7, 9, 9, 5]


def test_bootstrap_constant_and_deterministic():
    m, lo, hi = cluster_bootstrap(np.full(50, 4.0), np.arange(50))
    assert (m, lo, hi) == (4.0, 4.0, 4.0)
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    assert cluster_bootstrap(x, np.arange(300)) == cluster_bootstrap(x, np.arange(300))
    m, lo, hi = cluster_bootstrap(x, np.arange(300))
    assert lo < m < hi
    assert m == pytest.approx(x.mean())


def test_cluster_bootstrap_is_wider_for_correlated_games():
    # Each answer's 5 games share one value: really 100 observations, not 500.
    rng = np.random.default_rng(0)
    per_answer = rng.normal(size=100)
    values = np.repeat(per_answer, 5)
    clusters = np.repeat(np.arange(100), 5)
    _, lo_c, hi_c = cluster_bootstrap(values, clusters)
    _, lo_g, hi_g = cluster_bootstrap(values, np.arange(500))
    assert (hi_c - lo_c) > 1.8 * (hi_g - lo_g)  # about sqrt(5) = 2.2 times wider


def test_paired_difference(results):
    df = load_results(results)
    a = df.loc[(df.strategy == "s2") & (df.env == "wordle")]
    assert paired_difference(a, a) == (0.0, 0.0, 0.0)
    b = df.loc[(df.strategy == "s5") & (df.env == "wordle")]
    m, _, _ = paired_difference(a, b)
    assert m == pytest.approx(a.score.mean() - b.score.mean())
    with pytest.raises(ValueError):
        paired_difference(a, b.assign(seed=9))


def test_histogram_counts_every_game(results):
    df = load_results(results)
    run = df.loc[(df.strategy == "s2") & (df.env == "adversarial")]
    h = histogram(run, "adversarial")
    assert list(h.index) == ["1", "2", "3", "4", "5", "6", "7", "8", "lost"]
    assert h.sum() == len(run)
    assert h.tolist()[-1] == 4  # lost


def test_summary_and_tables(results):
    df = load_results(results)
    summary = summarize(df, ["s2", "s5"], n_boot=200)
    assert len(summary) == 6
    adv = summary[summary.env == "adversarial"].set_index("strategy")
    assert adv.loc["s2", "losses"] == 4 and adv.loc["s5", "losses"] == 0
    for env in ("wordle", "random", "adversarial"):
        rows = summary[summary.env == env].set_index("strategy")
        best = rows["mean"].idxmin()
        assert (rows.best == best).all()
        assert rows.loc[best, "diff_best"] == 0
    assert (summary.ci_lo <= summary["mean"]).all() and (summary["mean"] <= summary.ci_hi).all()
    t = e1_table(summary, "random")
    assert list(t.Strategy) == ["S2 max information", "S5 minimax"]
    assert "best" in t["Δ vs best [95% CI]"].tolist()
    assert len(e3_table(summary)) == 2


def test_cost_of_lying_is_paired_by_answer(results):
    df = load_results(results)
    cost = cost_of_lying(df, ["s2"], n_boot=200)
    assert set(cost.liar) == {"random", "adversarial"}
    r = cost[cost.liar == "random"].iloc[0]
    wordle = df[(df.strategy == "s2") & (df.env == "wordle")].score.mean()
    fib = df[(df.strategy == "s2") & (df.env == "random")].score.mean()
    assert r.cost == pytest.approx(fib - wordle)


def test_beam_width_names():
    assert beam_width("s4-p100") == 20
    assert beam_width("s4-k5-p100") == 5
    assert beam_width("s4-exact") is None
    assert beam_width("s2") is None


def test_beam_sweep(results):
    df = load_results(results)
    sweep = beam_sweep(df, timing_summary(pd.DataFrame()), n_boot=200)
    random = sweep[sweep.env == "random"]
    assert random.k.tolist() == [5, 20, 40]
    assert random.set_index("k").loc[20, "diff_k20"] == 0
    assert random.set_index("k").loc[40, "diff_k20"] == 0  # identical games
    assert random.set_index("k").loc[5, "diff_k20"] == 1


def _write_timing(results_dir):
    path = results_dir / "timing" / "traces" / "s2_random.jsonl"
    path.parent.mkdir(parents=True)
    recs = [
        {
            "strategy": "s2",
            "env": "random",
            "answer": a,
            "seed": 0,
            "turns": [{"move_time_s": 0.5}, {"move_time_s": 0.01}, {"move_time_s": 0.03}],
        }
        for a in ("w000", "w001")
    ]
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")


def test_timing_splits_opening_and_later_moves(results):
    _write_timing(results)
    t = timing_summary(load_timing(results / "timing")).set_index(["strategy", "env"])
    assert t.loc[("s2", "random"), "games"] == 2
    assert t.loc[("s2", "random"), "opening_s"] == pytest.approx(0.5)
    assert t.loc[("s2", "random"), "later_s"] == pytest.approx(0.02)
    s = summarize(load_results(results), ["s2", "s5"], load_timing(results / "timing"), n_boot=100)
    row = s[(s.strategy == "s2") & (s.env == "random")].iloc[0]
    assert row.opening_s == pytest.approx(0.5)
    assert np.isnan(s[(s.strategy == "s5") & (s.env == "random")].iloc[0].opening_s)


def test_run_analysis_writes_everything(results):
    _write_timing(results)
    summary = run_analysis(results, n_boot=100, traces=False, extras=False)
    out = summary.parent
    for name in ("e1_wordle", "e1_random", "e2_cost_of_lying", "e3_cross_play", "e4_beam_sweep"):
        assert (out / "tex" / f"{name}.tex").exists(), name
    for name in ("e1_means", "histograms", "e2_cost_of_lying", "e4_beam_sweep"):
        assert (out / f"{name}.pdf").exists(), name
    for name in (
        "e1_summary.csv",
        "e2_cost_of_lying.csv",
        "e4_beam_sweep.csv",
        "histograms.csv",
        "timing.csv",
        "e1_means.png",
        "histograms.png",
        "e2_cost_of_lying.png",
        "e4_beam_sweep.png",
    ):
        assert (out / name).exists(), name
    text = summary.read_text(encoding="utf-8")
    for heading in ("## E1", "## E2", "## E3", "## E4"):
        assert heading in text


def test_fmt_time_units():
    assert fmt_time(8.3e-6) == "8 µs"
    assert fmt_time(0.0087) == "8.7 ms"
    assert fmt_time(0.387) == "387 ms"
    assert fmt_time(3.607) == "3.6 s"
    assert fmt_time(float("nan")) == "–"


def test_wordle_check_compares_totals_with_the_optimum():
    n = 2315
    games = pd.DataFrame(
        {
            "strategy": "s2",
            "env": "wordle",
            "answer": [f"a{i}" for i in range(n)],
            "seed": 0,
            "won": [0] + [1] * (n - 1),  # one loss scores 7
            "guesses": [6] + [3] * 1150 + [4] * (n - 1151),
        }
    )
    partial = games.head(100).assign(strategy="s5")  # not the full list: skipped
    df = pd.concat([games, partial], ignore_index=True)
    df["score"] = score(df)
    t = wordle_check(df, ["s2", "s5"])
    total = 7 + 3 * 1150 + 4 * (n - 1151)
    assert t.Strategy.tolist() == ["S2 max information"]
    assert t["Total guesses"].iloc[0] == total
    assert t["Above optimum"].iloc[0].startswith(f"+{total - 7920} ")

import json

import numpy as np
import pytest

from fibble.env import GameRecord, Turn
from fibble.harness import EVAL_SEEDS
from fibble.heuristic import (
    FIT_SEEDS,
    MIN_SAMPLES,
    Heuristic,
    _pav,
    fit,
    fit_from_records,
    heuristic_path,
    samples,
)


def _record(b_sizes, won=True, max_guesses=8):
    turns = [Turn(0, 0, 0, None, None, n, n, 0.0) for n in b_sizes]
    return GameRecord("s2", "random", 0, 0, max_guesses, turns, won)


def test_fit_seeds_are_held_out():
    assert not set(FIT_SEEDS) & set(EVAL_SEEDS)


def test_samples_count_guesses_to_finish():
    ns, rs, losses = samples([_record([100, 10, 1]), _record([50, 5, 2, 1, 1, 1, 1, 1], won=False)])
    assert ns.tolist() == [100, 10, 1, 50, 5, 2, 1, 1, 1, 1, 1]
    # Won in 3: 3, 2, 1 to go. Lost with 8 allowed: counted as 9, 8, ..., 2 (a lower bound).
    assert rs.tolist() == [3, 2, 1, 9, 8, 7, 6, 5, 4, 3, 2]
    assert losses == 1


def test_pav_makes_a_non_decreasing_weighted_fit():
    y = np.array([1.0, 3.0, 2.0, 4.0])
    out = _pav(y, np.array([1.0, 1.0, 3.0, 1.0]))
    assert (np.diff(out) >= 0).all()
    assert out.tolist() == [1.0, 2.25, 2.25, 4.0]  # (3*1 + 2*3) / 4 = 2.25


def test_fit_recovers_a_known_curve():
    # Samples where r = 1 + log2(n) exactly, many per n.
    ns = np.repeat(np.arange(1, 400), MIN_SAMPLES)
    rs = 1 + np.log2(ns)
    h = fit(ns, rs)
    assert h(1) == 1.0
    for n in (2, 3, 8, 20, 100, 300):
        assert h(n) == pytest.approx(1 + np.log2(n), abs=0.05)


def test_h_is_anchored_monotone_and_extrapolates():
    rng = np.random.default_rng(0)
    ns = rng.integers(1, 500, size=5000)
    rs = 1 + np.log2(ns) + rng.normal(0, 0.5, size=ns.size)
    h = fit(ns, np.maximum(rs, 1))
    assert h(1) == 1.0
    grid = np.arange(1, 3000)
    assert (np.diff(h(grid)) >= -1e-12).all()
    assert h(3000) > h(499)  # beyond the last knot it keeps the last slope


def test_small_bins_are_merged():
    ns = np.array([2] * 5 + [3] * 5 + [4] * MIN_SAMPLES)
    # The two small bins merge forward into the n = 4 bin: knots (1, 1) and that bin.
    assert fit(ns, np.full(ns.size, 2.0)).meta["knots"] == 2


def test_small_last_bin_merges_backwards():
    ns = np.array([2] * MIN_SAMPLES + [3] * 5)
    # The 5 samples at n = 3 join the bin before them.
    assert fit(ns, np.full(ns.size, 2.0)).meta["knots"] == 2


def test_rejects_bad_knots():
    with pytest.raises(ValueError):  # does not start at h(1) = 1
        Heuristic(np.array([2.0, 3.0]), np.array([1.0, 2.0]), {})
    with pytest.raises(ValueError):  # h goes down
        Heuristic(np.array([1.0, 3.0]), np.array([1.0, 0.5]), {})
    with pytest.raises(ValueError):  # knots not strictly increasing
        Heuristic(np.array([1.0, 3.0, 3.0]), np.array([1.0, 2.0, 2.5]), {})


def test_save_and_load_round_trip(tmp_path):
    h = fit_from_records([_record([300, 30, 3, 1])] * MIN_SAMPLES, env="random")
    path = tmp_path / "h.json"
    h.save(path)
    again = Heuristic.load(path)
    assert np.array_equal(again.n, h.n) and np.array_equal(again.h, h.h)
    assert again.meta["games"] == MIN_SAMPLES
    assert json.loads(path.read_text())["meta"]["env"] == "random"


def test_missing_file_explains_how_to_fit(tmp_path):
    with pytest.raises(FileNotFoundError, match="fit-h"):
        Heuristic.load(tmp_path / "nope.json")


@pytest.mark.parametrize("lying", [True, False])
def test_committed_heuristics_are_sane(lying):
    path = heuristic_path(lying)
    if not path.exists():
        pytest.skip(f"{path.name} not fitted yet")
    h = Heuristic.load(path)
    # The file must come from the right mode and strategy (guards against a wrong
    # --out path or an accidental copy).
    assert h.meta["env"] == ("random" if lying else "wordle")
    assert h.meta["strategy"] == "s2"
    assert h(1) == 1.0
    assert h(2) == pytest.approx(1.5, abs=0.02)  # S2 guesses a candidate: 1.5 on average
    assert 3.0 < h(2315) < 6.0
    if lying:
        assert set(h.meta["seeds"]).isdisjoint(EVAL_SEEDS)

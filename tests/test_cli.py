import argparse

import pytest

from fibble.cli import _default_out, _strategy_options, main, sample_answers


@pytest.mark.parametrize(
    "extra",
    [
        ["--limit", "-5"],
        ["--limit", "0"],
        ["--workers", "0"],
        ["--max-guesses", "0"],
        ["--seeds", "-1"],
        ["--limit", "abc"],
    ],
)
def test_run_rejects_bad_numbers(extra, capsys):
    # argparse exits with code 2 before any game runs or any file is written.
    with pytest.raises(SystemExit) as exc:
        main(["run", "--strategy", "s1", "--env", "random", *extra])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "must be at least" in err or "not an integer" in err


def test_trace_rejects_negative_seed():
    with pytest.raises(SystemExit) as exc:
        main(["trace", "--strategy", "s1", "--env", "random", "--answer", "crane", "--seed", "-1"])
    assert exc.value.code == 2


@pytest.mark.parametrize("flag", [["--beam", "5"], ["--pool", "50"], ["--pool", "exact"]])
def test_s4_options_are_rejected_for_other_strategies(flag, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--strategy", "s2", "--env", "random", *flag])
    assert exc.value.code == 2
    assert "only applies to --strategy s4" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["-1", "all", "1.5"])
def test_pool_rejects_bad_values(bad):
    with pytest.raises(SystemExit):
        main(["run", "--strategy", "s4", "--env", "random", "--pool", bad])


def test_strategy_options():
    def opts(*extra):
        ns = argparse.Namespace(beam=None, pool=None)
        for k, v in zip(extra[::2], extra[1::2]):
            setattr(ns, k, v)
        return _strategy_options(ns)

    assert opts() == {}
    assert opts("beam", 5) == {"k": 5}
    assert opts("pool", 50) == {"pool": 50}
    assert opts("pool", "exact") == {"pool": None}  # exact search


def _run_args(**kw):
    base = {"env": "random", "seeds": None, "limit": None, "sample": None, "max_guesses": None}
    return argparse.Namespace(**{**base, **kw})


@pytest.mark.parametrize(
    "kw,name",
    [
        ({}, "s2_random.csv"),
        ({"seeds": [0, 1, 2, 3, 4]}, "s2_random.csv"),  # the default seeds
        ({"seeds": [0]}, "s2_random_seeds0.csv"),
        ({"limit": 10}, "s2_random_limit10.csv"),
        ({"max_guesses": 8}, "s2_random.csv"),  # the default limit for Fibble
        ({"max_guesses": 6}, "s2_random_max6.csv"),
        ({"seeds": [0], "limit": 100}, "s2_random_seeds0_limit100.csv"),
        ({"seeds": [0], "sample": 50}, "s2_random_seeds0_sample50.csv"),
    ],
)
def test_default_output_name_records_non_default_settings(kw, name):
    # A quick test run (e.g. --limit 10) must never replace the full results file.
    assert _default_out("s2", _run_args(**kw)).name == name


def test_sample_spreads_answers_over_the_list():
    s = sample_answers(5, 2315)
    assert s == [0, 578, 1157, 1736, 2314]
    assert sample_answers(1, 2315) == [0]
    assert sample_answers(5000, 10) == list(range(10))  # capped at the list size


def test_limit_and_sample_are_exclusive(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["run", "--strategy", "s1", "--env", "random", "--limit", "5", "--sample", "5"])
    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err

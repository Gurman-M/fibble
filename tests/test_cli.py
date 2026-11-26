import pytest

from fibble.cli import main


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

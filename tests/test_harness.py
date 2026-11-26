import csv
import json

import pytest

from fibble.harness import CSV_FIELDS, csv_row, run_batch, write_csv, write_traces
from fibble.words import build_word_lists


@pytest.fixture(scope="module")
def small_words(words):
    """40 answers and 100 extra guesses, so batch runs (and their cache) are tiny."""
    extras = words.guesses[words.num_answers : words.num_answers + 100]
    return build_word_lists(list(words.answers[:40]), list(extras))


def _rows(records, words):
    return [
        {k: v for k, v in csv_row(r, words).items() if k != "mean_move_time_s"} for r in records
    ]


def test_batch_covers_every_seed_and_answer_in_order(small_words, tmp_path):
    recs = run_batch("s1", "random", [0, 1], words=small_words, cache_dir=tmp_path)
    assert [(r.seed, r.answer) for r in recs] == [(s, a) for s in (0, 1) for a in range(40)]
    assert all(r.strategy == "s1" and r.env == "random" for r in recs)


def test_answer_subset(small_words, tmp_path):
    recs = run_batch("s1", "wordle", [0], answers=[3, 5], words=small_words, cache_dir=tmp_path)
    assert [r.answer for r in recs] == [3, 5]
    assert all(r.max_guesses == 6 for r in recs)


def test_workers_give_identical_results(small_words, tmp_path):
    kw = {"words": small_words, "cache_dir": tmp_path}
    one = run_batch("s1", "adversarial", [0, 1], **kw)
    two = run_batch("s1", "adversarial", [0, 1], workers=2, **kw)
    assert _rows(one, small_words) == _rows(two, small_words)


def test_csv_and_traces(small_words, tmp_path):
    recs = run_batch("s1", "random", [0], words=small_words, cache_dir=tmp_path)
    csv_path = tmp_path / "out" / "s1_random.csv"
    write_csv(recs, csv_path, small_words)
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == CSV_FIELDS
    assert len(rows) == 40
    assert rows[0]["answer"] == small_words.answers[0]
    assert {r["won"] for r in rows} <= {"0", "1"}

    trace_path = tmp_path / "out" / "traces" / "s1_random.jsonl"
    write_traces(recs, trace_path, small_words)
    lines = trace_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 40
    first = json.loads(lines[0])
    assert len(first["turns"]) == recs[0].num_guesses


def test_rejects_bad_arguments(small_words, tmp_path):
    with pytest.raises(ValueError):
        run_batch("s1", "fibble", [0], words=small_words, cache_dir=tmp_path)
    with pytest.raises(ValueError):
        run_batch("s1", "random", [-1], words=small_words, cache_dir=tmp_path)
    with pytest.raises(ValueError):
        run_batch("s1", "random", [0], words=small_words, cache_dir=tmp_path, workers=0)

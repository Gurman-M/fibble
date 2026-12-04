"""Batch runs: one strategy against every answer, under one or more seeds.

Each game gives one CSV row with these fields: strategy, env, answer, seed, won,
guesses, mean_move_time_s. Optionally, the full turn-by-turn records are written
as JSON Lines for traces and the report.

Games are independent and seeded per (seed, answer), so splitting them across
worker processes gives the same results as running them in one process; only
the timings differ.

Timing caveats, both affecting ``mean_move_time_s``:

* Parallel workers compete for CPU cores, caches and memory bandwidth, so each
  move takes longer than it would alone.
* Greedy strategies cache moves by history. With the cache on, repeated moves
  (above all the opening) cost almost nothing, so mean move times underestimate
  the real cost of computing a move, and they change with the worker count.

For move-time numbers in the report, run with ``workers=1`` and
``strategy_kwargs={"use_cache": False}`` (CLI: ``--workers 1 --no-cache``).
The guesses and outcomes are identical either way.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tqdm import tqdm

from fibble.env import MODES, GameRecord, play_game
from fibble.matrix import CACHE_DIR, load_pattern_matrix
from fibble.strategies import make_strategy
from fibble.words import PROJECT_ROOT, WordLists, load_words

RESULTS_DIR = PROJECT_ROOT / "results"
CSV_FIELDS = ("strategy", "env", "answer", "seed", "won", "guesses", "mean_move_time_s")
EVAL_SEEDS = (0, 1, 2, 3, 4)
"""Seeds for evaluation runs. Fitting h(|B|) for S4 must use different seeds."""


def default_seeds(env: str) -> list[int]:
    """Five seeds against the random liar, one for the deterministic environments.

    S1 is still random in Wordle and adversarial mode, so pass more seeds
    explicitly if you want several runs of it there.
    """
    return list(EVAL_SEEDS) if env == "random" else [EVAL_SEEDS[0]]


class _Runner:
    """Holds what one process needs to play games: the matrix and a strategy."""

    def __init__(self, strategy, env, strategy_kwargs, words, cache_dir, max_guesses):
        # Load pattern matrix here so that every worker shares the same one
        self.matrix = load_pattern_matrix(words, cache_dir)
        self.strategy = make_strategy(strategy, self.matrix, **strategy_kwargs)
        self.env = env
        self.max_guesses = max_guesses

    def play(self, job: tuple[int, int]) -> GameRecord:
        seed, answer = job
        return play_game(self.strategy, self.matrix, answer, self.env, seed, self.max_guesses)


_worker: _Runner | None = None  # one per worker process


def _init_worker(*args) -> None:
    global _worker
    _worker = _Runner(*args)


def _play_in_worker(job: tuple[int, int]) -> GameRecord:
    if _worker is None:  # `raise`, not `assert`, so -O can't remove the check
        raise RuntimeError("worker process was not initialised")
    return _worker.play(job)


def run_batch(
    strategy: str,
    env: str,
    seeds: Sequence[int],
    answers: Sequence[int] | None = None,
    *,
    strategy_kwargs: dict | None = None,
    words: WordLists | None = None,
    cache_dir: Path = CACHE_DIR,
    max_guesses: int | None = None,
    workers: int = 1,
    progress: bool = False,
) -> list[GameRecord]:
    """Play every (seed, answer) pair and return the records in (seed, answer) order.

    ``answers`` are answer indices and default to all of them. With
    ``workers > 1``, games are spread over that many processes. Each process
    memory-maps the cached matrix, so they share one copy of it.
    """
    if env not in MODES:
        raise ValueError(f"unknown env {env!r}; expected one of {MODES}")
    if any(s < 0 for s in seeds):
        raise ValueError("seeds must be non-negative")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    words = words or load_words()
    answers = range(words.num_answers) if answers is None else answers
    jobs = [(seed, a) for seed in seeds for a in answers]
    args = (strategy, env, strategy_kwargs or {}, words, cache_dir, max_guesses)
    # Progress bar for games being run
    bar = {"total": len(jobs), "disable": not progress, "desc": f"{strategy}/{env}", "unit": "game"}

    if workers == 1:
        runner = _Runner(*args)
        return [runner.play(job) for job in tqdm(jobs, **bar)]

    # Load (and if needed build) the cache once here, so workers don't race to build it.
    load_pattern_matrix(words, cache_dir)
    # The number of games each worker plays
    chunksize = max(1, len(jobs) // (workers * 16))
    # Executes _play_in_worker for every job in jobs, distributed across workers
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=args) as pool:
        return list(tqdm(pool.map(_play_in_worker, jobs, chunksize=chunksize), **bar))


def csv_row(record: GameRecord, words: WordLists) -> dict:
    """The CSV row for one game (answer as a word, not an index)."""
    return {
        "strategy": record.strategy,
        "env": record.env,
        "answer": words.answers[record.answer],
        "seed": record.seed,
        "won": int(record.won),
        "guesses": record.num_guesses,
        "mean_move_time_s": f"{record.mean_move_time_s:.6f}",
    }


def write_csv(records: Iterable[GameRecord], path: Path, words: WordLists) -> None:
    """One row per game. Overwrites ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_row(r, words) for r in records)


def write_traces(records: Iterable[GameRecord], path: Path, words: WordLists) -> None:
    """One JSON object per line, with the full turn-by-turn record. Overwrites ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict(words), ensure_ascii=False) + "\n")


def read_traces(path: Path, words: WordLists) -> list[GameRecord]:
    """The records in a trace file written by ``write_traces``."""
    with path.open(encoding="utf-8") as f:
        return [GameRecord.from_dict(json.loads(line), words) for line in f if line.strip()]

"""Command-line entry point: ``uv run fibble <command>``.

Commands so far:

* ``build-cache``: precompute the pattern matrix.
* ``run``: batch-play a strategy and write results to a CSV (plus optional traces).
* ``trace``: play one game and print it turn by turn.

``fit-h``, ``analyze`` and ``play`` will be added in later tasks.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

from fibble.env import MODES, play_game
from fibble.harness import RESULTS_DIR, default_seeds, run_batch, write_csv, write_traces
from fibble.matrix import CACHE_DIR, build_pattern_matrix, cache_path, load_pattern_matrix
from fibble.strategies import STRATEGIES, make_strategy
from fibble.words import load_words


def _build_cache(args: argparse.Namespace) -> None:
    words = load_words()
    path = cache_path(words, CACHE_DIR)
    if path.exists() and not args.force:
        print(f"Cache already exists: {path}\n(use --force to rebuild it)")
        return
    print(f"Building {words.num_guesses} x {words.num_answers} pattern matrix...")
    t0 = time.perf_counter()
    path = build_pattern_matrix(words, CACHE_DIR)
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {path}")


def _run(args: argparse.Namespace) -> None:
    words = load_words()
    seeds = args.seeds if args.seeds is not None else default_seeds(args.env)
    answers = range(min(args.limit, words.num_answers)) if args.limit is not None else None
    out = args.out or RESULTS_DIR / f"{args.strategy}_{args.env}.csv"

    t0 = time.perf_counter()
    records = run_batch(
        args.strategy,
        args.env,
        seeds,
        answers,
        strategy_kwargs={"use_cache": not args.no_cache},
        words=words,
        max_guesses=args.max_guesses,
        workers=args.workers,
        progress=True,
    )
    elapsed = time.perf_counter() - t0

    write_csv(records, out, words)
    print(f"Wrote {len(records)} games to {out}")
    if args.traces:
        trace_path = out.parent / "traces" / f"{out.stem}.jsonl"
        write_traces(records, trace_path, words)
        print(f"Wrote traces to {trace_path}")

    wins = [r for r in records if r.won]
    mean = sum(r.num_guesses for r in wins) / len(wins) if wins else float("nan")
    print(
        f"{args.strategy} vs {args.env}, seeds {seeds}: "
        f"won {len(wins)}/{len(records)} ({100 * len(wins) / len(records):.2f}%), "
        f"mean guesses when won {mean:.3f}, {elapsed:.1f}s"
    )
    caveats = []
    if args.workers > 1:
        caveats.append(f"a {args.workers}-worker run")
    if not args.no_cache:
        caveats.append("cached moves")
    if caveats:
        print(
            f"Note: move times include {' and '.join(caveats)}; "
            "use --workers 1 --no-cache to report them."
        )


def _int_at_least(minimum: int):
    """argparse type: an integer >= ``minimum``, with a clear error otherwise."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {value}")
        return value

    return parse


_positive = _int_at_least(1)
_non_negative = _int_at_least(0)


def _trace(args: argparse.Namespace) -> None:
    words = load_words()
    word = args.answer.lower()
    if word not in words.answers:
        sys.exit(f"{args.answer!r} is not in the answer list")
    matrix = load_pattern_matrix(words)
    strategy = make_strategy(args.strategy, matrix)
    record = play_game(
        strategy, matrix, words.index_of(word), args.env, args.seed, args.max_guesses
    )
    print(record.format(words))


def main(argv: list[str] | None = None) -> None:
    # Traces print emoji; make sure a redirected Windows stdout can encode them.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="fibble", description="Fibble solver tools.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-cache", help="precompute and cache the pattern matrix")
    p.add_argument("--force", action="store_true", help="rebuild even if a cache exists")
    p.set_defaults(func=_build_cache)

    def add_game_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--strategy", required=True, choices=list(STRATEGIES))
        p.add_argument("--env", required=True, choices=MODES)
        p.add_argument(
            "--max-guesses",
            type=_positive,
            default=None,
            help="default: 6 for wordle, 8 for fibble",
        )

    p = sub.add_parser("run", help="play a strategy against every answer and write a CSV")
    add_game_args(p)
    p.add_argument(
        "--seeds",
        type=_non_negative,
        nargs="+",
        default=None,
        help="default: 0-4 for random, 0 otherwise",
    )
    p.add_argument("--limit", type=_positive, default=None, help="only the first N answers")
    p.add_argument("--out", type=Path, default=None, help="default: results/<strategy>_<env>.csv")
    p.add_argument("--traces", action="store_true", help="also write results/traces/*.jsonl")
    p.add_argument("--workers", type=_positive, default=1, help="processes to use (default 1)")
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="recompute every move (for timing runs; results are identical)",
    )
    p.set_defaults(func=_run)

    p = sub.add_parser("trace", help="play one game and print it turn by turn")
    add_game_args(p)
    p.add_argument("--answer", required=True)
    p.add_argument("--seed", type=_non_negative, default=0)
    p.set_defaults(func=_trace)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

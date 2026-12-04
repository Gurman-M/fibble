"""Command-line entry point: ``uv run fibble <command>``.

Commands so far:

* ``build-cache``: precompute the pattern matrix.
* ``run``: batch-play a strategy and write results to a CSV (plus optional traces).
* ``trace``: play one game and print it turn by turn.
* ``fit-h``: fit S4's leaf heuristic h(|B|) from held-out S2 games.
* ``s4-opening``: precompute and save S4's opening move for a mode.
* ``analyze``: tables, figures and example traces for the report.
* ``pool-check``: S4's pooled vs exact follow-up search on 12 fixed positions.
* ``s5-pruning``: replay S5's games and log how many guesses each move scores.
* ``play``: the demo, where a human guesses (with agent hints).
* ``liar``: the demo, where a human lies and the agent guesses.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

from fibble import openings
from fibble.env import MAX_GUESSES, MODES, play_game
from fibble.harness import (
    EVAL_SEEDS,
    RESULTS_DIR,
    default_seeds,
    run_batch,
    write_csv,
    write_traces,
)
from fibble.heuristic import FIT_SEEDS, fit_from_records, heuristic_path
from fibble.matrix import CACHE_DIR, build_pattern_matrix, cache_path, load_pattern_matrix
from fibble.strategies import STRATEGIES, make_strategy
from fibble.strategies.beam import BeamExpectimax
from fibble.traces import format_annotated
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
    answers = _answer_subset(args, words.num_answers)

    t0 = time.perf_counter()
    records = run_batch(
        args.strategy,
        args.env,
        seeds,
        answers,
        strategy_kwargs={"use_cache": not args.no_cache, **_strategy_options(args)},
        words=words,
        max_guesses=args.max_guesses,
        workers=args.workers,
        progress=True,
    )
    elapsed = time.perf_counter() - t0

    out = args.out or _default_out(records[0].strategy, args)
    write_csv(records, out, words)
    print(f"Wrote {len(records)} games to {out}")
    if args.traces:
        trace_path = out.parent / "traces" / f"{out.stem}.jsonl"
        write_traces(records, trace_path, words)
        print(f"Wrote traces to {trace_path}")

    wins = [r for r in records if r.won]
    mean = sum(r.num_guesses for r in wins) / len(wins) if wins else float("nan")
    print(
        f"{records[0].strategy} vs {args.env}, seeds {seeds}: "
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


def sample_answers(n: int, num_answers: int) -> list[int]:
    """``n`` answer indices spread evenly over the (alphabetical) answer list."""
    n = min(n, num_answers)
    return sorted({round(i * (num_answers - 1) / max(n - 1, 1)) for i in range(n)})


def _answer_subset(args: argparse.Namespace, num_answers: int) -> list[int] | None:
    """The answers selected by --limit (the first N) or --sample (N spread evenly)."""
    if args.limit is not None:
        return list(range(min(args.limit, num_answers)))
    if args.sample is not None:
        return sample_answers(args.sample, num_answers)
    return None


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
    strategy = make_strategy(args.strategy, matrix, **_strategy_options(args))
    record = play_game(
        strategy, matrix, words.index_of(word), args.env, args.seed, args.max_guesses
    )
    print(format_annotated(record, words, matrix))


def _default_out(strategy_name: str, args: argparse.Namespace) -> Path:
    """results/<strategy>_<env>[_settings].csv

    The strategy's own name carries its options (e.g. "s4-k5-p100"). Run settings
    that differ from the defaults are added too, so a quick test run such as
    ``--limit 10`` can never replace the full results file.
    """
    parts = [strategy_name, args.env]
    if args.seeds is not None and list(args.seeds) != default_seeds(args.env):
        parts.append("seeds" + "-".join(map(str, args.seeds)))
    if args.limit is not None:
        parts.append(f"limit{args.limit}")
    if args.sample is not None:
        parts.append(f"sample{args.sample}")
    if args.max_guesses is not None and args.max_guesses != MAX_GUESSES[args.env]:
        parts.append(f"max{args.max_guesses}")
    return RESULTS_DIR / ("_".join(parts) + ".csv")


def _strategy_options(args: argparse.Namespace) -> dict:
    """Strategy-specific constructor options from the command line (S4 only so far)."""
    opts: dict = {}
    if getattr(args, "beam", None) is not None:
        opts["k"] = args.beam
    if getattr(args, "pool", None) is not None:
        opts["pool"] = None if args.pool == "exact" else args.pool
    return opts


def _pool_arg(text: str) -> int | str:
    """argparse type for --pool: a non-negative integer, or 'exact'."""
    if text.lower() == "exact":
        return "exact"
    return _non_negative(text)


def _s4_opening(args: argparse.Namespace) -> None:
    words = load_words()
    matrix = load_pattern_matrix(words)
    strategy = BeamExpectimax(matrix, **_strategy_options(args))
    lying = args.env == "random"
    print(f"Computing the {strategy.name} opening for {'Fibble' if lying else 'Wordle'}...")
    entry = openings.compute_and_save(strategy, lying, words)
    print(
        f"{entry['word']} in {entry['seconds']}s -> {strategy.opening_book} "
        f"(key {openings.entry_key(lying, strategy.k, strategy.pool)})"
    )


def _fit_h(args: argparse.Namespace) -> None:
    words = load_words()
    lying = args.env == "random"
    seeds = args.seeds if args.seeds is not None else (list(FIT_SEEDS) if lying else [0])
    if lying and set(seeds) & set(EVAL_SEEDS):
        sys.exit(
            f"fit-h: seeds {sorted(set(seeds) & set(EVAL_SEEDS))} are evaluation seeds; "
            f"fit h on held-out seeds such as {list(FIT_SEEDS)}"
        )
    t0 = time.perf_counter()
    records = run_batch("s2", args.env, seeds, words=words, workers=args.workers, progress=True)
    h = fit_from_records(records, strategy="s2", env=args.env, seeds=seeds)
    out = args.out or heuristic_path(lying)
    h.save(out)
    print(
        f"Fitted h from {len(records)} S2 games ({h.meta['samples']} turns, "
        f"{h.meta['losses']} losses) in {time.perf_counter() - t0:.1f}s -> {out}"
    )
    for n in (1, 2, 3, 5, 10, 20, 50, 100, 300, 1000, words.num_answers):
        print(f"  h({n}) = {h(n):.3f}")


def _analyze(args: argparse.Namespace) -> None:
    from fibble.analysis import run_analysis  # pandas and matplotlib load only when needed

    t0 = time.perf_counter()
    path = run_analysis(
        args.results,
        args.out,
        args.boot,
        traces=not args.no_traces,
        example_answer=args.example,
        extras=not args.no_extras,
    )
    print(f"Wrote tables and figures to {path.parent} in {time.perf_counter() - t0:.1f}s")
    print(f"Summary: {path}")


def _pool_check(args: argparse.Namespace) -> None:
    from fibble.poolcheck import pool_check_path, run_pool_check, summarize_pool_check

    words = load_words()
    t0 = time.perf_counter()
    check = run_pool_check(load_pattern_matrix(words), words)
    path = pool_check_path(args.results)
    check.to_csv(path, index=False)
    print(summarize_pool_check(check).round(4).to_string(index=False))
    print(f"Wrote {path} in {time.perf_counter() - t0:.0f}s")


def _s5_pruning(args: argparse.Namespace) -> None:
    from fibble.diagnostics import S5_PRUNING_FILE, pruning_summary, s5_pruning_run

    t0 = time.perf_counter()
    moves = s5_pruning_run({env: default_seeds(env) for env in args.env}, args.workers)
    path = args.results / S5_PRUNING_FILE
    moves.to_csv(path, index=False)
    print(pruning_summary(moves).to_string(index=False))
    print(f"Wrote {len(moves)} moves to {path} in {time.perf_counter() - t0:.0f}s")


def _play(args: argparse.Namespace) -> None:
    from fibble.play import play_guesser

    words = load_words()
    if args.answer is not None and args.answer.lower() not in words.answers:
        sys.exit(f"{args.answer!r} is not in the answer list")
    matrix = load_pattern_matrix(words)
    play_guesser(
        matrix,
        words,
        args.env,
        answer=args.answer,
        seed=args.seed,
        hints=args.hints,
        max_guesses=args.max_guesses,
    )


def _liar(args: argparse.Namespace) -> None:
    from fibble.play import Quit, play_liar

    words = load_words()
    matrix = load_pattern_matrix(words)
    try:
        play_liar(
            matrix,
            words,
            args.strategy,
            answer=args.answer,
            strategy_kwargs=_strategy_options(args),
        )
    except Quit:
        pass


def main(argv: list[str] | None = None) -> None:
    """Parse ``argv`` (default: sys.argv) and run the chosen command."""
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
        add_s4_args(p)

    def add_s4_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--beam", type=_positive, default=None, help="S4 only: beam width k")
        p.add_argument(
            "--pool",
            type=_pool_arg,
            default=None,
            help="S4 only: follow-up search pool size, or 'exact' (default 100)",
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
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=_positive, default=None, help="only the first N answers")
    subset.add_argument(
        "--sample",
        type=_positive,
        default=None,
        help="only N answers spread evenly over the list (for timing runs)",
    )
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

    p = sub.add_parser("fit-h", help="fit S4's heuristic h(|B|) from held-out S2 games")
    p.add_argument(
        "--env",
        required=True,
        choices=("random", "wordle"),
        help="random: the Fibble h (also used against the adversarial liar)",
    )
    p.add_argument(
        "--seeds",
        type=_non_negative,
        nargs="+",
        default=None,
        help=f"default: {list(FIT_SEEDS)} for random (never 0-4), 0 for wordle",
    )
    p.add_argument("--workers", type=_positive, default=1)
    p.add_argument("--out", type=Path, default=None, help="default: data/h_<fibble|wordle>.json")
    p.set_defaults(func=_fit_h)

    p = sub.add_parser("s4-opening", help="precompute and save S4's opening move")
    p.add_argument(
        "--env",
        required=True,
        choices=("random", "wordle"),
        help="random: the Fibble opening (also used against the adversarial liar)",
    )
    add_s4_args(p)
    p.set_defaults(func=_s4_opening, strategy="s4")

    p = sub.add_parser("analyze", help="write the report's tables, figures and example traces")
    p.add_argument("--results", type=Path, default=RESULTS_DIR, help="default: results/")
    p.add_argument("--out", type=Path, default=None, help="default: <results>/analysis/")
    p.add_argument("--boot", type=_positive, default=2000, help="bootstrap resamples")
    p.add_argument("--no-traces", action="store_true", help="skip the replayed example games")
    p.add_argument("--example", default="crane", help="answer for the example games")
    p.add_argument("--no-extras", action="store_true", help="skip the diagnostic sections")
    p.set_defaults(func=_analyze)

    p = sub.add_parser("pool-check", help="S4 pooled vs exact follow-up on 12 positions (~20 min)")
    p.add_argument("--results", type=Path, default=RESULTS_DIR, help="default: results/")
    p.set_defaults(func=_pool_check)

    p = sub.add_parser("s5-pruning", help="replay S5's games and log its pruning per move")
    p.add_argument("--env", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--workers", type=_positive, default=1)
    p.add_argument("--results", type=Path, default=RESULTS_DIR, help="default: results/")
    p.set_defaults(func=_s5_pruning)

    p = sub.add_parser("play", help="demo: you guess, the game lies; ask the agent for hints")
    p.add_argument("--env", choices=MODES, default="random", help="default: random")
    p.add_argument("--answer", default=None, help="default: a random answer")
    p.add_argument("--seed", type=_non_negative, default=None, help="default: random")
    p.add_argument(
        "--hints",
        choices=[s for s in STRATEGIES if s != "s1"],
        default="s4",
        help="strategy that gives hints (default s4)",
    )
    p.add_argument("--max-guesses", type=_positive, default=None)
    p.set_defaults(func=_play)

    p = sub.add_parser("liar", help="demo: you pick the answer and lie, the agent guesses")
    p.add_argument("--strategy", choices=list(STRATEGIES), default="s4", help="default: s4")
    p.add_argument("--answer", default=None, help="default: asked at the start")
    add_s4_args(p)
    p.set_defaults(func=_liar)

    args = parser.parse_args(argv)
    for flag in ("beam", "pool"):
        if getattr(args, flag, None) is not None and getattr(args, "strategy", None) != "s4":
            parser.error(f"--{flag} only applies to --strategy s4")
    args.func(args)


if __name__ == "__main__":
    main()

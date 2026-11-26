"""Command-line entry point: ``uv run fibble <command>``.

Only ``build-cache`` exists so far. The ``run``, ``fit-h``, ``analyze`` and
``play`` commands will be added in later tasks.
"""

from __future__ import annotations

import argparse
import time

from fibble.matrix import CACHE_DIR, build_pattern_matrix, cache_path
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fibble", description="Fibble solver tools.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-cache", help="precompute and cache the pattern matrix")
    p.add_argument("--force", action="store_true", help="rebuild even if a cache exists")
    p.set_defaults(func=_build_cache)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

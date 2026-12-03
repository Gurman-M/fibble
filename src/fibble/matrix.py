"""The precomputed pattern matrix: ``M[g, a] = pat(guesses[g], answers[a])``.

For the full lists the matrix is 12,972 × 2,315 uint8 (about 30 MB). It is built
once with vectorized NumPy and cached in ``cache/`` as ``.npy``. The cache file
name includes a fingerprint of the word lists and the build version. If either
changes, the old file is ignored and a new one is built, so a stale matrix can
never be loaded by mistake.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from fibble.patterns import GREEN, NUM_TILES, YELLOW
from fibble.words import PROJECT_ROOT, WordLists, load_words

CACHE_DIR = PROJECT_ROOT / "cache"
# Increase this whenever compute_patterns changes, so old caches are rebuilt.
BUILD_VERSION = 1
DEFAULT_CHUNK = 1000
_ALPHABET = 26


def words_to_codes(words: Sequence[str]) -> np.ndarray:
    """Turn words into an (n, 5) uint8 array of letter codes, a=0 … z=25."""
    raw = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8)
    return (raw - ord("a")).reshape(len(words), NUM_TILES)


def compute_patterns(
    guesses: Sequence[str], answers: Sequence[str], chunk_size: int = DEFAULT_CHUNK
) -> np.ndarray:
    """Honest pattern codes for every (guess, answer) pair, as (len(guesses), len(answers)) uint8.

    This is a vectorized version of ``patterns.pat``, using the same duplicate-letter
    rule. Guesses are processed in chunks so the temporary arrays stay small (about
    60 MB per chunk of 1,000 for the full answer list). For each chunk:

    1. ``green`` marks every position where the guess and answer letters match.
    2. ``budget[k, a, L]`` counts the copies of letter L in answer a that aren't
       green for some guess i. These are the copies that can still produce a yellow.
    3. Positions are scanned left to right. A non-green guess letter is yellow if
       the budget for that letter is still positive, and each yellow uses up one copy.
    4. code: each colour is one base-3 digit (gray 0, yellow 1, green 2).
       The first tile is the most significant digit. Max value is 242.
    """
    G = words_to_codes(guesses)
    A = words_to_codes(answers)
    n_answers = len(A)
    out = np.empty((len(G), n_answers), dtype=np.uint8)
    ans_idx = np.arange(n_answers)

    for start in range(0, len(G), chunk_size):
        g = G[start : start + chunk_size]
        n = len(g)  # n = chunk_size except for last chunk
        # Compares letters of guess and answer (faster than nested loops) and results in T/F matrix
        green = (
            g[:, None, :] == A[None, :, :]
        )  # (n, n_answers, 5) = [guess index, answer index, letter position]

        # Step 2: count the answer letters that can still make a yellow.
        # budget[i, a, L] = number of copies of letter L in answer a,
        # at positions that are not green for guess i.
        #
        # For each position j: add 1 to the counter of answer a's letter
        # at position j, but only if position j is not green.
        #
        # ans_idx and A[:, j] are paired item by item, so answer a gets
        # only its own letter A[a, j]. (With ":" in place of ans_idx,
        # NumPy would give every answer every letter.)
        # Each answer selects exactly one slot per j, so no slot repeats
        # and "+=" counts correctly.
        budget = np.zeros((n, n_answers, _ALPHABET), dtype=np.uint8)
        for j in range(NUM_TILES):
            budget[:, ans_idx, A[:, j]] += ~green[:, :, j]

        # Steps 3 and 4: go through the tile positions from left to right.
        # For each (guess r, answer a) pair, budget[rows, cols, letter]
        # selects budget[r, a, L], where L is guess r's letter at this position.
        #
        # A tile is yellow if it is not green and the answer still has an
        # unused copy of L. Each yellow uses up one copy, so a repeated
        # guess letter gets yellow only as many times as the answer allows.
        rows = np.arange(n)[:, None]  # (n, 1), guess number r
        cols = ans_idx[None, :]  # (1, m) answer number a
        code = np.zeros((n, n_answers), dtype=np.uint8)
        for i in range(NUM_TILES):
            letter = g[:, i][:, None]  # (n, 1), guess r's letter at position i
            yellow = ~green[:, :, i] & (budget[rows, cols, letter] > 0)
            budget[rows, cols, letter] -= yellow
            colour = np.where(green[:, :, i], np.uint8(GREEN), yellow * np.uint8(YELLOW))
            code = code * np.uint8(3) + colour.astype(np.uint8)

        out[start : start + n] = code

    return out


def fingerprint(words: WordLists) -> str:
    """Short hash of both word lists, in order, plus the build version."""
    h = hashlib.sha256(f"v{BUILD_VERSION}\n".encode())
    h.update("\n".join(words.answers).encode())
    h.update(b"\n--\n")
    h.update("\n".join(words.guesses).encode())
    return h.hexdigest()[:12]


_CACHE_PREFIX = "pattern_matrix_"


def cache_path(words: WordLists, cache_dir: Path = CACHE_DIR) -> Path:
    """The cache file for these word lists (the name includes their fingerprint)."""
    return cache_dir / f"{_CACHE_PREFIX}{fingerprint(words)}.npy"


def remove_stale_caches(keep: Path) -> list[Path]:
    """Delete every other pattern-matrix file in ``keep``'s folder. Returns what was removed.

    This also removes leftover ``.tmp.npy`` files from interrupted builds. Other
    files in the folder are left alone. On Windows a file that another process
    has memory-mapped can't be deleted, so it is skipped and cleaned up on the
    next build.
    """
    removed = []
    for old in keep.parent.glob(f"{_CACHE_PREFIX}*.npy"):
        if old == keep:
            continue
        try:
            old.unlink()
            removed.append(old)
        except OSError:
            pass
    return removed


def build_pattern_matrix(words: WordLists | None = None, cache_dir: Path = CACHE_DIR) -> Path:
    """Compute the full matrix and save it to the cache. Returns the file path.

    It writes to a temporary file first and then renames it, so a build that is
    interrupted never leaves a half-written cache file behind. Once the new file
    is in place, older cache files are removed.
    """
    words = words or load_words()
    path = cache_path(words, cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    matrix = compute_patterns(words.guesses, words.answers)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, matrix)
    os.replace(tmp, path)
    remove_stale_caches(keep=path)
    return path


def load_pattern_matrix(
    words: WordLists | None = None,
    cache_dir: Path = CACHE_DIR,
    rebuild: bool = False,
    mmap: bool = True,
) -> np.ndarray:
    """Return the (num_guesses, num_answers) uint8 matrix, building it if needed.

    With ``mmap=True`` the file is memory-mapped read-only, so worker processes
    share one copy of the pages instead of each loading 30 MB.
    """
    words = words or load_words()
    path = cache_path(words, cache_dir)
    if rebuild or not path.exists():
        build_pattern_matrix(words, cache_dir)
    matrix = np.load(path, mmap_mode="r" if mmap else None)
    expected = (words.num_guesses, words.num_answers)
    if matrix.shape != expected or matrix.dtype != np.uint8:
        raise ValueError(f"corrupt cache {path}: shape {matrix.shape}, dtype {matrix.dtype}")
    return matrix

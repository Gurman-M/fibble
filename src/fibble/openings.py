"""Saved S4 opening moves (an "opening book").

S4's first move is the same in every game of a mode, because every game starts
from the full B. At |B| = 2,315 it is also by far the slowest move. Computing it
once and saving it lets a live demo start at once, and saves every worker
process from recomputing it.

Each entry is keyed by mode, k and pool, e.g. ``fibble-k20-p100``. It also
stores fingerprints of the pattern matrix (the word lists) and of the leaf
heuristic h. An entry is only used if both still match, so refitting h or
changing the word lists can never bring back a stale opening. In that case S4
just computes the move again.
"""

from __future__ import annotations

import hashlib
import json
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fibble.belief import Belief
from fibble.words import DATA_DIR

if TYPE_CHECKING:
    from fibble.heuristic import Heuristic
    from fibble.strategies.beam import BeamExpectimax
    from fibble.words import WordLists

OPENINGS_PATH = DATA_DIR / "s4_openings.json"

_matrix_fingerprints: dict[int, tuple[np.ndarray, str]] = {}


def matrix_fingerprint(matrix: np.ndarray) -> str:
    """CRC of the matrix contents and shape (cached per matrix object)."""
    cached = _matrix_fingerprints.get(id(matrix))
    if cached is not None and cached[0] is matrix:
        return cached[1]
    crc = zlib.crc32(np.ascontiguousarray(matrix).tobytes())
    fp = f"{matrix.shape[0]}x{matrix.shape[1]}-{crc:08x}"
    _matrix_fingerprints[id(matrix)] = (matrix, fp)
    return fp


def heuristic_fingerprint(h: Heuristic) -> str:
    """Short hash of h(|B|); a book entry is reused only if h has not changed."""
    data = json.dumps({"n": h.n.tolist(), "h": h.h.tolist()})
    return hashlib.sha256(data.encode()).hexdigest()[:12]


def entry_key(lying: bool, k: int, pool: int | None) -> str:
    """Book key such as "fibble-k20-p100" or "wordle-k20-exact"."""
    return f"{'fibble' if lying else 'wordle'}-k{k}-{'exact' if pool is None else f'p{pool}'}"


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def lookup(strategy: BeamExpectimax, lying: bool, path: Path | None = None) -> int | None:
    """The saved opening for this strategy's settings, or None if there is no valid one."""
    path = path or strategy.opening_book
    if path is None:
        return None
    entry = _read(path).get(entry_key(lying, strategy.k, strategy.pool))
    if entry is None:
        return None
    if entry["matrix"] != matrix_fingerprint(strategy.matrix):
        return None
    if entry["h"] != heuristic_fingerprint(strategy.heuristic(lying)):
        return None
    return int(entry["guess"])


def compute_and_save(
    strategy: BeamExpectimax,
    lying: bool,
    words: WordLists | None = None,
    path: Path | None = None,
) -> dict:
    """Run S4's full search from the initial belief and save the result to the book."""
    path = path or strategy.opening_book or OPENINGS_PATH
    t0 = time.perf_counter()
    guess = strategy.search(Belief.initial(strategy.matrix, lying))
    entry = {
        "guess": guess,
        "word": None if words is None else words.guesses[guess],
        "lying": lying,
        "k": strategy.k,
        "pool": strategy.pool,
        "matrix": matrix_fingerprint(strategy.matrix),
        "h": heuristic_fingerprint(strategy.heuristic(lying)),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    book = _read(path)
    book[entry_key(lying, strategy.k, strategy.pool)] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(book, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return entry

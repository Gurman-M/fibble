import json

import numpy as np
import pytest

from fibble import openings
from fibble.belief import Belief
from fibble.env import AgentView, Step
from fibble.heuristic import Heuristic
from fibble.matrix import compute_patterns
from fibble.strategies.beam import BeamExpectimax
from fibble.words import build_word_lists

H = Heuristic(np.array([1.0, 2.0, 10.0, 100.0]), np.array([1.0, 1.5, 2.4, 3.3]), {})
H_OTHER = Heuristic(np.array([1.0, 2.0, 100.0]), np.array([1.0, 1.5, 3.0]), {})
RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def small(words):
    """60 answers and 200 extra guesses: a full-B search takes well under a second."""
    extras = words.guesses[words.num_answers : words.num_answers + 200]
    wl = build_word_lists(list(words.answers[:60]), list(extras))
    m = compute_patterns(wl.guesses, wl.answers)
    m.flags.writeable = False
    return wl, m


def s4(matrix, book, h=H, **kw):
    return BeamExpectimax(
        matrix, k=3, pool=20, heuristics={True: h, False: h}, opening_book=book, **kw
    )


def opening_view(matrix, lying=True):
    return AgentView(Belief.initial(matrix, lying), (), 8, RNG)


def test_entry_key():
    assert openings.entry_key(True, 20, 100) == "fibble-k20-p100"
    assert openings.entry_key(False, 5, None) == "wordle-k5-exact"


def test_saved_opening_is_used_and_matches_the_search(small, tmp_path):
    wl, m = small
    book = tmp_path / "book.json"
    entry = openings.compute_and_save(s4(m, book), lying=True, words=wl)
    assert entry["word"] == wl.guesses[entry["guess"]]
    assert json.loads(book.read_text())["fibble-k3-p20"]["guess"] == entry["guess"]

    strat = s4(m, book)
    assert strat.choose(opening_view(m)) == entry["guess"]
    assert strat.opening_book_hits == 1
    assert s4(m, None).search(Belief.initial(m, True)) == entry["guess"]


def test_no_book_or_no_entry_means_compute(small, tmp_path):
    _, m = small
    for book in (None, tmp_path / "missing.json"):
        strat = s4(m, book)
        strat.choose(opening_view(m))
        assert strat.opening_book_hits == 0


@pytest.mark.parametrize(
    "change",
    ["heuristic", "matrix", "k", "pool", "mode"],
)
def test_stale_or_mismatched_entries_are_ignored(small, tmp_path, change):
    wl, m = small
    book = tmp_path / "book.json"
    openings.compute_and_save(s4(m, book), lying=True, words=wl)
    lying = True
    if change == "heuristic":
        strat = s4(m, book, h=H_OTHER)
    elif change == "matrix":
        other = m.copy()
        other[0, 0] = (int(other[0, 0]) + 1) % 243  # same shape, different contents
        strat, m = s4(other, book), other
    elif change == "k":
        strat = BeamExpectimax(m, k=4, pool=20, heuristics={True: H}, opening_book=book)
    elif change == "pool":
        strat = BeamExpectimax(m, k=3, pool=None, heuristics={True: H}, opening_book=book)
    else:
        strat, lying = s4(m, book), False
    assert openings.lookup(strat, lying) is None
    strat.choose(opening_view(m, lying))
    assert strat.opening_book_hits == 0


def test_timing_runs_never_use_the_book(small, tmp_path):
    wl, m = small
    book = tmp_path / "book.json"
    openings.compute_and_save(s4(m, book), lying=True, words=wl)
    strat = s4(m, book, use_cache=False)
    strat.choose(opening_view(m))
    assert strat.opening_book_hits == 0


def test_book_is_only_for_the_first_move(small, tmp_path):
    wl, m = small
    book = tmp_path / "book.json"
    openings.compute_and_save(s4(m, book), lying=True, words=wl)
    strat = s4(m, book)
    b = Belief.initial(m, True).after(0, 0)
    strat.choose(AgentView(b, (Step(0, 0),), 7, RNG))
    assert strat.opening_book_hits == 0


def test_committed_book_matches_the_current_data(full_matrix):
    # Every saved opening must still be valid for the committed word lists and h.
    if not openings.OPENINGS_PATH.exists():
        pytest.skip("no opening book yet")
    book = json.loads(openings.OPENINGS_PATH.read_text(encoding="utf-8"))
    for key, entry in book.items():
        strat = BeamExpectimax(full_matrix, k=entry["k"], pool=entry["pool"])
        assert openings.lookup(strat, entry["lying"]) == entry["guess"], key

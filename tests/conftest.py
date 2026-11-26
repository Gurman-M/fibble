"""Shared fixtures. The full matrix is computed in memory once per test session
(about 5s), so tests never depend on, or write to, the real cache/ folder."""

import pytest

from fibble.matrix import compute_patterns
from fibble.words import load_words


@pytest.fixture(scope="session")
def words():
    return load_words()


@pytest.fixture(scope="session")
def full_matrix(words):
    m = compute_patterns(words.guesses, words.answers)
    m.flags.writeable = False
    return m


@pytest.fixture(scope="session")
def one_letter_apart(words):
    """(guess, answer): the first pair of answers that differ in exactly one position.

    Guessing one against the other gives four greens and a grey. That's the setup
    for the "four-green trap", where a lie can make the wrong guess look consistent.
    """
    for i, w in enumerate(words.answers):
        for j, v in enumerate(words.answers):
            if i != j and sum(x != y for x, y in zip(w, v)) == 1:
                return i, j
    raise AssertionError("no such pair")

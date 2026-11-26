"""Load the Wordle word lists from ``data/``.

The lists are committed to the repository and never downloaded at runtime.

Index convention used throughout the project: the guess list starts with the
2,315 answers in file order, then the 10,657 extra allowed words. Answer ``i``
is therefore also guess ``i``, so the pattern matrix needs no extra lookup to
find "guess the candidate itself".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ANSWERS_FILE = "answers.txt"
ALLOWED_FILE = "allowed.txt"
WORD_LENGTH = 5


def load_word_file(path: Path) -> list[str]:
    """Given the path to the text file, read one word per line.
    Then lowercase it, strip whitespace, skip blank lines and
    remove duplicates, keeping the first occurrence of the word.

    Raises ValueError if any word is not exactly five ASCII letters.
    """
    words: list[str] = []
    seen: set[str] = set()
    # start=1 because we want the line numbers to start counting from 1
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        word = line.strip().lower()
        if not word:
            continue
        if len(word) != WORD_LENGTH or not (word.isascii() and word.isalpha()):
            raise ValueError(f"{path.name}:{line_number}: not a 5-letter word: {line!r}")
        if word not in seen:
            seen.add(word)
            words.append(word)
    return words


# Frozen because answers and guesses should not be changed during the game
@dataclass(frozen=True)
class WordLists:
    """The answer list and the full guess list (stored as answers first, then extras)."""

    answers: tuple[str, ...]
    guesses: tuple[str, ...]
    guess_index: dict[str, int] = field(repr=False, compare=False)

    @property
    def num_answers(self) -> int:
        return len(self.answers)

    @property
    def num_guesses(self) -> int:
        return len(self.guesses)

    def is_valid_guess(self, word: str) -> bool:
        return word.lower() in self.guess_index

    def index_of(self, word: str) -> int:
        """Guess index of ``word``. For an answer, this is also its answer index."""
        return self.guess_index[word.lower()]


def build_word_lists(answers: list[str], extras: list[str]) -> WordLists:
    """Combine the two lists. Extras that are also answers are dropped.
    We want the order of guesses to be (answers, extras) so answer i = guess i.
    """
    answer_set = set(answers)
    guesses = tuple(answers) + tuple(w for w in extras if w not in answer_set)
    return WordLists(
        answers=tuple(answers),
        guesses=guesses,
        guess_index={w: i for i, w in enumerate(guesses)},
    )


@cache
def load_words(data_dir: Path = DATA_DIR) -> WordLists:
    """Load and cache the word lists from ``data_dir``."""
    return build_word_lists(
        load_word_file(data_dir / ANSWERS_FILE),
        load_word_file(data_dir / ALLOWED_FILE),
    )

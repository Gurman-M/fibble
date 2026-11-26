import numpy as np
import pytest

import fibble.matrix as matrix_module
from fibble.matrix import (
    build_pattern_matrix,
    cache_path,
    compute_patterns,
    load_pattern_matrix,
    words_to_codes,
)
from fibble.patterns import ALL_GREEN, pat
from fibble.words import build_word_lists, load_words


@pytest.fixture(scope="module")
def words():
    return load_words()


@pytest.fixture(scope="module")
def full_matrix(words):
    return compute_patterns(words.guesses, words.answers)


def test_words_to_codes():
    codes = words_to_codes(["abcde", "zzzzz"])
    assert codes.dtype == np.uint8
    assert codes.tolist() == [[0, 1, 2, 3, 4], [25] * 5]


def test_shape_and_dtype(full_matrix):
    assert full_matrix.shape == (12972, 2315)
    assert full_matrix.dtype == np.uint8
    assert full_matrix.max() <= ALL_GREEN


def test_random_cells_match_reference_pat(full_matrix, words):
    rng = np.random.default_rng(0)
    # Creates two arrays of 10,000 random ints (indices of guesses and answers)
    gs = rng.integers(0, words.num_guesses, size=10_000)
    As = rng.integers(0, words.num_answers, size=10_000)
    for g, a in zip(gs, As):
        assert full_matrix[g, a] == pat(words.guesses[g], words.answers[a]), (
            words.guesses[g],
            words.answers[a],
        )


def test_duplicate_heavy_rows_match_reference(full_matrix, words):
    # Every guess with a repeated letter, against every answer with one too.
    dup_g = [i for i, w in enumerate(words.guesses) if len(set(w)) < 5][:150]
    dup_a = [i for i, w in enumerate(words.answers) if len(set(w)) < 5]
    for g in dup_g:
        for a in dup_a:
            assert full_matrix[g, a] == pat(words.guesses[g], words.answers[a])


def test_all_green_exactly_on_the_diagonal(full_matrix, words):
    # Answers come first in the guess list, so guess i == answer i for i < 2315.
    gs, As = np.nonzero(full_matrix == ALL_GREEN)
    assert len(gs) == words.num_answers
    assert np.array_equal(gs, As)


@pytest.mark.parametrize("chunk", [1, 7, 4096])
def test_chunk_size_does_not_change_result(full_matrix, words, chunk):
    sub = compute_patterns(words.guesses[:50], words.answers, chunk_size=chunk)
    assert np.array_equal(sub, full_matrix[:50])


def test_cache_build_and_reload(tmp_path):
    small = build_word_lists(["speed", "abide", "crane"], ["geese", "llama"])
    m = load_pattern_matrix(small, cache_dir=tmp_path)  # builds
    assert m.shape == (5, 3)
    assert cache_path(small, tmp_path).exists()
    assert m[small.index_of("speed"), 1] == pat("speed", "abide")
    again = load_pattern_matrix(small, cache_dir=tmp_path, mmap=False)
    assert np.array_equal(m, again)
    assert not list(tmp_path.glob("*.tmp.npy"))


def test_cache_name_changes_with_word_lists(tmp_path):
    a = build_word_lists(["speed", "abide"], [])
    b = build_word_lists(["abide", "speed"], [])
    assert cache_path(a, tmp_path) != cache_path(b, tmp_path)


def test_cache_name_changes_with_build_version(tmp_path, monkeypatch):
    small = build_word_lists(["speed", "abide"], [])
    before = cache_path(small, tmp_path)
    monkeypatch.setattr(matrix_module, "BUILD_VERSION", matrix_module.BUILD_VERSION + 1)
    assert cache_path(small, tmp_path) != before


def test_build_removes_stale_caches_only(tmp_path):
    a = build_word_lists(["speed", "abide"], [])
    b = build_word_lists(["abide", "speed"], [])
    old = build_pattern_matrix(a, tmp_path)
    leftover_tmp = tmp_path / "pattern_matrix_deadbeef.tmp.npy"
    leftover_tmp.write_bytes(b"")
    unrelated = [tmp_path / "notes.txt", tmp_path / "other.npy"]
    for f in unrelated:
        f.write_bytes(b"")

    new = build_pattern_matrix(b, tmp_path)

    assert new.exists()
    assert not old.exists()
    assert not leftover_tmp.exists()
    assert all(f.exists() for f in unrelated)


def test_real_cache_matches_fresh_build(full_matrix, words):
    # Catches a stale cache/ file, e.g. compute_patterns changed without a
    # BUILD_VERSION bump. Skipped rather than built, so the test suite never
    # writes 30 MB into the project folder.
    path = cache_path(words)
    if not path.exists():
        pytest.skip(f"no cache at {path}; run `uv run fibble build-cache` first")
    cached = load_pattern_matrix(words)
    assert np.array_equal(cached, full_matrix)

import pytest

from fibble.words import build_word_lists, load_word_file, load_words


def test_official_list_sizes():
    words = load_words()
    assert words.num_answers == 2315
    assert words.num_guesses == 2315 + 10657 == 12972
    assert len(set(words.guesses)) == words.num_guesses


def test_answers_come_first_in_guess_list():
    words = load_words()
    assert words.guesses[: words.num_answers] == words.answers
    for i in (0, 1, 1000, words.num_answers - 1):
        assert words.index_of(words.answers[i]) == i


def test_index_lookup_is_case_insensitive():
    words = load_words()
    assert words.index_of("ABACK") == words.index_of("aback")
    assert words.is_valid_guess("Salet")
    assert not words.is_valid_guess("zzzzz")


def test_loader_lowercases_strips_and_dedupes(tmp_path):
    f = tmp_path / "w.txt"
    f.write_text("ABACK\r\n  abase \n\naback\nAbAsE\nabate\n", encoding="utf-8")
    assert load_word_file(f) == ["aback", "abase", "abate"]


@pytest.mark.parametrize("bad", ["abc", "abcdef", "ab1de", "cafés"])
def test_loader_rejects_non_words(tmp_path, bad):
    f = tmp_path / "w.txt"
    f.write_text(f"aback\n{bad}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=":2:"):
        load_word_file(f)


def test_extras_overlapping_answers_are_dropped():
    words = build_word_lists(["aback", "abase"], ["zonal", "aback", "zoned"])
    assert words.guesses == ("aback", "abase", "zonal", "zoned")

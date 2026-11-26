import pytest

from fibble.patterns import (
    ALL_GREEN,
    ALL_GREY,
    GREEN,
    GREY,
    NUM_PATTERNS,
    YELLOW,
    decode,
    encode,
    feedback,
    parse,
    pat,
    render,
)

# (guess, answer, expected) -- each one checked by hand.
CASES = [
    # The second E is grey because ABIDE has only one E.
    ("speed", "abide", "⬜⬜🟨⬜🟨"),
    ("crane", "crane", "🟩🟩🟩🟩🟩"),
    ("fuzzy", "check", "⬜⬜⬜⬜⬜"),
    # A green later in the word uses up the answer's only spare E, so the earlier E is grey.
    ("geese", "these", "⬜⬜🟩🟩🟩"),
    # Two copies in the answer give two yellows.
    ("llama", "hello", "🟨🟨⬜⬜⬜"),
    # Green and yellow for the same letter: B is green at tile 3, and BABES's other B makes tile 2 yellow.
    ("abbey", "babes", "🟨🟨🟩🟩⬜"),
    # Three Es in the guess, two in the answer: one green, one yellow, one grey.
    ("eerie", "there", "🟨⬜🟨⬜🟩"),
    # A letter that isn't in the answer stays grey even when repeated.
    ("mamma", "abbey", "⬜🟨⬜⬜⬜"),
]


@pytest.mark.parametrize("guess,answer,expected", CASES)
def test_pat_hand_checked(guess, answer, expected):
    assert render(pat(guess, answer)) == expected


def test_all_green_and_all_grey_codes():
    assert pat("crane", "crane") == ALL_GREEN == 242
    assert pat("fuzzy", "check") == ALL_GREY == 0


def test_tile_one_is_most_significant():
    assert encode((GREEN, GREY, GREY, GREY, GREY)) == 2 * 81  # 2 * 3^4
    assert encode((GREY, GREY, GREY, GREY, YELLOW)) == 1


def test_encode_decode_round_trip():
    seen = set()
    for code in range(NUM_PATTERNS):
        colours = decode(code)
        assert len(colours) == 5 and set(colours) <= {GREY, YELLOW, GREEN}
        assert encode(colours) == code
        seen.add(colours)
    assert len(seen) == NUM_PATTERNS


@pytest.mark.parametrize("bad", [-1, NUM_PATTERNS])
def test_decode_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        decode(bad)


def test_encode_rejects_bad_input():
    with pytest.raises(ValueError):
        encode((0, 1, 2))
    with pytest.raises(ValueError):
        encode((0, 1, 2, 3, 0))


def test_feedback_rejects_wrong_length():
    with pytest.raises(ValueError):
        feedback("abc", "crane")


@pytest.mark.parametrize("text", ["bbyby", "BB Y BY", "..y.y", "00101", "⬜⬜🟨⬜🟨", "⬛⬛🟨⬛🟨"])
def test_parse_accepts_several_notations(text):
    assert parse(text) == pat("speed", "abide")


def test_parse_render_round_trip():
    for code in range(NUM_PATTERNS):
        assert parse(render(code)) == code


def test_parse_rejects_unknown_chars():
    with pytest.raises(ValueError):
        parse("bbqbb")
    with pytest.raises(ValueError):
        parse("bbb")

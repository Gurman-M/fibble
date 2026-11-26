import numpy as np

from fibble.patterns import (
    ALL_GREY,
    GREEN,
    GREY,
    HAMMING,
    LIES_PER_ROW,
    NUM_PATTERNS,
    YELLOW,
    Lie,
    decode,
    encode,
    lies,
)


def test_ten_distinct_one_tile_lies_for_every_row():
    for code in range(NUM_PATTERNS):
        options = lies(code)
        assert len(options) == LIES_PER_ROW == 10
        rows = [lie.row for lie in options]
        assert len(set(rows)) == 10
        assert code not in rows
        for lie in options:
            true, shown = decode(code), decode(lie.row)
            changed = [i for i in range(5) if true[i] != shown[i]]
            assert changed == [lie.tile]
            assert shown[lie.tile] == lie.colour


def test_lies_are_exactly_the_rows_at_distance_one():
    for code in range(NUM_PATTERNS):
        expected = set(np.nonzero(HAMMING[code] == 1)[0].tolist())
        assert {lie.row for lie in lies(code)} == expected


def test_lie_order_is_tile_then_colour():
    options = lies(ALL_GREY)
    assert [(lie.tile, lie.colour) for lie in options] == [
        (t, c) for t in range(5) for c in (YELLOW, GREEN)
    ]
    assert options[0] == Lie(0, YELLOW, encode((YELLOW, GREY, GREY, GREY, GREY)))


def test_hamming_table():
    assert HAMMING.shape == (NUM_PATTERNS, NUM_PATTERNS)
    assert np.array_equal(HAMMING, HAMMING.T)
    assert (np.diag(HAMMING) == 0).all()
    assert HAMMING.max() == 5
    assert HAMMING[0, NUM_PATTERNS - 1] == 5  # all grey vs all green
    assert not HAMMING.flags.writeable

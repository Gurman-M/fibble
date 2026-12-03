import pytest

from fibble.env import play_game
from fibble.patterns import GREEN, GREY, YELLOW, decode, encode, lies, parse, render
from fibble.play import Quit, parse_lie, play_guesser, play_liar
from fibble.strategies import make_strategy


class Script:
    """Feeds scripted lines to ``ask`` and records everything said."""

    def __init__(self, *lines):
        self.lines = list(lines)
        self.prompts: list[str] = []
        self.said: list[str] = []

    def ask(self, prompt):
        self.prompts.append(prompt)
        if not self.lines:
            raise EOFError
        return self.lines.pop(0)

    def say(self, text):
        self.said.append(text)

    @property
    def text(self):
        return "\n".join(self.said)


# ---------------------------------------------------------------------------
# Human guesser
# ---------------------------------------------------------------------------


def test_guesser_wins_and_sees_the_trace(full_matrix, words):
    s = Script("xyzzy", "help", "crane")
    rec = play_guesser(full_matrix, words, "random", answer="crane", seed=3, ask=s.ask, say=s.say)
    assert rec.won and rec.num_guesses == 1
    assert "'XYZZY' is not a valid guess" in s.text
    assert "You won in 1! The answer was CRANE." in s.text
    assert "human | random | answer CRANE" in s.text  # the annotated trace


def test_guesser_feedback_follows_the_game_rules(full_matrix, words):
    s = Script("slate", "pious", "left", "quit")
    rec = play_guesser(full_matrix, words, "random", answer="crane", seed=0, ask=s.ask, say=s.say)
    assert not rec.won and rec.num_guesses == 2
    for t in rec.turns:  # one tile lied on every row
        assert sum(a != b for a, b in zip(decode(t.true_row), decode(t.shown_row))) == 1
        assert render(t.shown_row) in s.text
    n = rec.turns[-1].b_after
    assert f"{n} candidate" in s.said[-4]  # the reply to "left"
    assert "Quitting." in s.text and "The answer was CRANE." in s.text


def test_guesser_hint_matches_the_strategy(full_matrix, words):
    s = Script("hint", "quit")
    play_guesser(
        full_matrix, words, "random", answer="crane", seed=0, hints="s2", ask=s.ask, say=s.say
    )
    pick = make_strategy("s2", full_matrix)
    rec = play_game(pick, full_matrix, words.index_of("crane"), "random", 0)
    first = words.guesses[rec.turns[0].guess].upper()
    assert f"S2 (max information) suggests {first}" in s.text
    assert "could win" in s.text  # candidate guesses are marked


def test_guesser_random_answer_is_reproducible(full_matrix, words):
    a = play_guesser(full_matrix, words, "wordle", seed=7, ask=Script().ask, say=Script().say)
    b = play_guesser(full_matrix, words, "wordle", seed=7, ask=Script().ask, say=Script().say)
    assert a.answer == b.answer and a.seed == 7
    assert a.num_guesses == 0  # EOF right away counts as quitting


def test_guesser_rejects_unknown_answer(full_matrix, words):
    with pytest.raises(ValueError):
        play_guesser(full_matrix, words, answer="zzzzz", ask=Script().ask, say=Script().say)


def test_guesser_runs_out_of_guesses(full_matrix, words):
    s = Script("slate", "pious")
    rec = play_guesser(
        full_matrix, words, "wordle", answer="crane", max_guesses=2, ask=s.ask, say=s.say
    )
    assert not rec.won and rec.num_guesses == 2
    assert "Out of guesses. The answer was CRANE." in s.text


# ---------------------------------------------------------------------------
# Human liar
# ---------------------------------------------------------------------------

TRUE = encode([GREEN, GREY, YELLOW, GREY, GREEN])  # 🟩⬜🟨⬜🟩


@pytest.mark.parametrize(
    "text,tile,colour",
    [
        ("2y", 1, YELLOW),
        ("2 yellow", 1, YELLOW),
        ("tile 2 -> g", 1, GREEN),
        ("1 grey", 0, GREY),
        ("5:b", 4, GREY),
        ("gyybg", 1, YELLOW),  # a full row
        ("🟩⬜🟨⬜⬜", 4, GREY),
    ],
)
def test_parse_lie(text, tile, colour):
    lie = parse_lie(text, TRUE)
    assert (lie.tile, lie.colour) == (tile, colour)
    assert lie in lies(TRUE)


@pytest.mark.parametrize(
    "text,message",
    [
        ("2 grey", "already grey"),
        ("6y", "numbered 1 to 5"),
        ("2 purple", "unknown colour"),
        ("gbybg", "true row"),
        ("ggggg", "more than one tile"),
        ("hello there", "can't read"),
    ],
)
def test_parse_lie_rejects_invalid_lies(text, message):
    with pytest.raises(ValueError, match=message):
        parse_lie(text, TRUE)


def test_liar_auto_plays_like_the_adversarial_liar(full_matrix, words):
    # Typing "auto" every row picks the adversarial lie, so the game must match
    # an adversarial-liar game exactly.
    s = Script(*["auto"] * 8)
    rec = play_liar(full_matrix, words, "s2", answer="crane", ask=s.ask, say=s.say)
    ref = play_game(
        make_strategy("s2", full_matrix), full_matrix, words.index_of("crane"), "adversarial", 0
    )
    assert [t.guess for t in rec.turns] == [t.guess for t in ref.turns]
    assert [t.shown_row for t in rec.turns] == [t.shown_row for t in ref.turns]
    assert rec.won == ref.won and rec.env == "human liar"


def test_liar_reprompts_until_the_lie_is_valid(full_matrix, words):
    s = Script("?", "ggggg", "1 yellow", "quit")  # SOARE vs CRANE: tile 1 is grey
    rec = play_liar(full_matrix, words, "s2", answer="crane", ask=s.ask, say=s.say)
    first = rec.turns[0]
    assert first.lie_tile == 0 and first.lie_colour == YELLOW
    assert first.shown_row != first.true_row
    assert "<- adversarial pick" in s.text  # the "?" listing
    assert s.text.count("leaves") == 10  # one line per possible lie
    assert "Not allowed: that row changes more than one tile" in s.text
    assert len(rec.turns) == 1 and "Quitting." in s.text


def test_liar_asks_for_the_answer(full_matrix, words):
    s = Script("zzzzz", "crane", "quit")
    rec = play_liar(full_matrix, words, "s2", ask=s.ask, say=s.say)
    assert "'ZZZZZ' is not in the answer list." in s.text
    assert words.answers[rec.answer] == "crane"
    with pytest.raises(Quit):
        play_liar(full_matrix, words, "s2", ask=Script("quit").ask, say=Script().say)


def test_parse_accepts_typed_rows():
    assert parse("gyybg") == encode([GREEN, YELLOW, YELLOW, GREY, GREEN])


def test_listed_lie_codes_parse_back_to_the_same_lie(full_matrix, words):
    # Every "3b: tile 3 -> grey" style line in the "?" listing must round-trip.
    s = Script("?", "quit")
    play_liar(full_matrix, words, "s2", answer="crane", ask=s.ask, say=s.say)
    true_row = full_matrix[words.index_of("soare"), words.index_of("crane")]
    listed = [line.split(":")[0].strip() for line in s.said if "leaves" in line]
    assert len(listed) == 10
    for code, lie in zip(listed, lies(int(true_row)), strict=True):
        assert parse_lie(code, int(true_row)) == lie


def test_a_stopped_game_is_not_called_lost(full_matrix, words):
    s = Script("slate", "quit")
    play_guesser(full_matrix, words, "random", answer="crane", seed=1, ask=s.ask, say=s.say)
    assert "stopped after 1 of 8" in s.text and "lost" not in s.text
    assert "not yet" in s.text and "never" not in s.text

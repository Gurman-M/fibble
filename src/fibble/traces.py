"""Annotated game traces: |B| after each row, and the row where each lie is caught.

A lie on row r is *caught* after row j (j >= r) when every candidate still in B
after row j agrees on which tile lied on row r. From then on the agent knows
which tile of row r to distrust. That is the first row where the remaining
candidates leave only one possible lie position. The true answer is always in B, so
the tile they agree on is the real lie tile.

If the game is won before that happens, the lie is caught by the win: the
answer is known, so every lie is known. If the game is lost first, the lie is
never caught. Wordle games have no lies, so nothing is annotated.
"""

from __future__ import annotations

import numpy as np

from fibble.belief import Belief
from fibble.env import GameRecord
from fibble.patterns import ALL_GREEN, NUM_PATTERNS, decode, render
from fibble.words import WordLists

_COLOUR_NAMES = ("grey", "yellow", "green")


def _diff_tile_table() -> np.ndarray:
    """DIFF_TILE[t, o]: the tile where rows t and o differ, or -1 unless exactly one does."""
    rows = np.array([decode(code) for code in range(NUM_PATTERNS)])  # (243, 5)
    differ = rows[:, None, :] != rows[None, :, :]  # (243, 243, 5)
    table = np.where(differ.sum(axis=2) == 1, differ.argmax(axis=2), -1)
    return table.astype(np.int8)


DIFF_TILE = _diff_tile_table()
DIFF_TILE.flags.writeable = False


def beliefs_after(record: GameRecord, matrix: np.ndarray) -> list[Belief | None]:
    """B after each turn (None for the winning turn, which ends the game)."""
    b = Belief.initial(matrix, lying=record.env != "wordle")
    out: list[Belief | None] = []
    for t in record.turns:
        if t.guess == record.answer:
            out.append(None)
            continue
        b = b.after(t.guess, t.shown_row)
        out.append(b)
    return out


def caught_rows(record: GameRecord, matrix: np.ndarray) -> list[int | None]:
    """For each turn (0-based), the turn after which its lie is caught.

    None for turns with no lie (Wordle, or the winning guess) and for lies that
    are still not caught when the game ends without a win. A lie caught by the win gets the
    index of the winning turn.
    """
    if record.env == "wordle":
        return [None] * len(record.turns)
    after = beliefs_after(record, matrix)
    caught: list[int | None] = []
    for r, turn in enumerate(record.turns):
        if turn.lie_tile is None:
            caught.append(None)
            continue
        found = None
        for j in range(r, len(record.turns)):
            b = after[j]
            if b is None:  # the win: the answer, and so every lie, is now known
                found = j
                break
            tiles = DIFF_TILE[matrix[turn.guess, b.candidates], turn.shown_row]
            if (tiles == tiles[0]).all():
                found = j
                break
        caught.append(found)
    return caught


def format_annotated(record: GameRecord, words: WordLists, matrix: np.ndarray) -> str:
    """The trace as a fixed-width table, one row per turn, with the "lie caught" column.

    Used by ``fibble trace`` and for the report's example games.
    """
    finished = record.won or record.num_guesses >= record.max_guesses
    if record.won:
        result = f"won in {record.num_guesses}"
    elif finished:
        result = f"lost ({record.max_guesses} used)"
    else:
        result = f"stopped after {record.num_guesses} of {record.max_guesses}"
    answer = words.answers[record.answer].upper()
    lines = [f"{record.strategy} | {record.env} | answer {answer} | seed {record.seed} | {result}"]
    lying = record.env != "wordle"
    caught = caught_rows(record, matrix)
    header = " #  guess  shown  true   |B| before -> after"
    if lying:
        header += "   lie              lie caught"
    lines.append(header)
    for i, (t, c) in enumerate(zip(record.turns, caught, strict=True), start=1):
        word = words.guesses[t.guess].upper()
        if t.guess == record.answer:
            lines.append(f"{i:2}. {word}  {render(ALL_GREEN)}  solved")
            continue
        line = f"{i:2}. {word}  {render(t.shown_row)}  {render(t.true_row)}  {t.b_before:5} -> {t.b_after:<5}"
        if lying and t.lie_tile is not None and t.lie_colour is not None:
            lie = f"tile {t.lie_tile + 1} -> {_COLOUR_NAMES[t.lie_colour]}"
            if c is None:
                when = "never" if finished else "not yet"
            elif c == i - 1:
                when = "same row"
            elif record.turns[c].guess == record.answer:
                when = f"by the win (row {c + 1})"
            else:
                when = f"after row {c + 1}"
            line += f"  {lie:<16} {when}"
        lines.append(line)
    return "\n".join(line.rstrip() for line in lines)

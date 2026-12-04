import numpy as np
import pandas as pd
import pytest

from fibble import diagnostics as D
from fibble.env import GameRecord, play_game
from fibble.patterns import decode
from fibble.poolcheck import positions, summarize_pool_check
from fibble.scoring import pattern_histogram
from fibble.strategies import make_strategy
from fibble.traces import caught_rows


@pytest.fixture(scope="module")
def games(full_matrix, words):
    """A few real S2 games per env, as {(strategy, env): records}."""
    s2 = make_strategy("s2", full_matrix)
    answers = [words.index_of(w) for w in ("crane", "watch", "lowly", "abbey")]
    return {
        ("s2", env): [play_game(s2, full_matrix, a, env, 0) for a in answers]
        for env in ("wordle", "random", "adversarial")
    }


def test_trace_round_trip(games, words):
    for recs in games.values():
        for r in recs:
            back = GameRecord.from_dict(r.to_dict(words), words)
            assert back.turns == [
                t.__class__(**{**t.__dict__, "move_time_s": round(t.move_time_s, 6)})
                for t in r.turns
            ]
            assert (back.answer, back.won, back.env) == (r.answer, r.won, r.env)


def test_information_and_trajectory(games):
    turns = D.turns_frame(games)
    ipr = D.information_per_row(turns).set_index("env")
    t = turns.loc[~turns.win & (turns.env == "random")]
    assert ipr.loc["random", "mean_bits"] == pytest.approx(np.log2(t.b_before / t.b_after).mean())
    assert ipr.loc["wordle", "mean_bits"] > ipr.loc["random", "mean_bits"]  # lies cost bits
    traj = D.b_trajectory(turns)
    first = traj.loc[traj.turn == 1]
    assert (first.geo_mean.round(6) == 2315).all() and (first.games == 4).all()


def test_opener_information(full_matrix, words):
    table, best = D.opener_information(full_matrix, words, openers=("soare", "slate"))
    assert best["wordle"][0] == "soare" and best["fibble"][0] == "soare"
    assert 0 < best["fibble"][1] < best["wordle"][1]
    assert table.Opener.tolist()[0] == "SOARE"


def test_move_agreement_stops_at_the_first_difference(games):
    recs = games[("s2", "random")]
    same = D.move_agreement(recs, recs)
    assert same["same"] == same["moves"] == sum(len(r.turns) for r in recs)
    assert same["identical"] == len(recs)
    changed = [GameRecord(**{**r.__dict__, "turns": list(r.turns)}) for r in recs]
    t0 = changed[0].turns[0]
    changed[0].turns[0] = t0.__class__(**{**t0.__dict__, "guess": t0.guess + 1})
    diff = D.move_agreement(changed, recs)
    assert diff["moves"] == same["moves"] - len(recs[0].turns) + 1
    assert diff["same"] == diff["moves"] - 1 and diff["identical"] == len(recs) - 1


def test_word_families():
    fam = D.word_families(["catch", "hatch", "watch", "match", "crane", "crate"])
    assert fam["catch"] == ("_ATCH", 4)
    assert fam["crane"] == ("CRA_E", 2)


def test_losses_overlap_and_win_rate():
    rows = []
    for s, lost in (("s2", {"a", "b"}), ("s5", {"b"})):
        for a in "abcd":
            rows.append(
                {
                    "strategy": s,
                    "env": "adversarial",
                    "answer": a,
                    "seed": 0,
                    "won": int(a not in lost),
                }
            )
    df = pd.DataFrame(rows)
    lost = D.lost_answers(df)
    assert lost == {"s2": ["a", "b"], "s5": ["b"]}
    ov = D.loss_overlap(lost, ["s2", "s5"]).set_index("Strategy")
    assert ov.iloc[0].tolist() == [2, 1] and ov.iloc[1].tolist() == [1, 1]
    wr = D.win_rate_vs(df, ["s2", "s5"], n_boot=200)
    assert wr.iloc[0]["Win % difference [95% CI]"].startswith("+25.00")


def test_lie_detection_matches_caught_rows(games, full_matrix):
    recs = {k: v for k, v in games.items() if k[1] == "random"}
    out = D.lie_detection(recs, full_matrix).iloc[0]
    caught = [c for r in recs[("s2", "random")] for c in caught_rows(r, full_matrix)]
    lies = sum(t.lie_tile is not None for r in recs[("s2", "random")] for t in r.turns)
    assert out.lies == lies and len(caught) >= lies
    assert sum(out[k] for k in D.CATCH_BUCKETS) == pytest.approx(100)


def test_liar_choices(games):
    changes, tiles = D.liar_choices(D.turns_frame(games), ["s2"])
    for t in (changes, tiles):
        for col in ("Random liar", "Adversarial liar"):
            assert sum(float(x.rstrip("%")) for x in t[col]) == pytest.approx(100, abs=0.2)
    assert len(changes) == 6 and len(tiles) == 5
    for change in changes["True → shown"]:
        a, b = change.split(" → ")
        assert a != b


def test_pigeonhole_bound_formula(full_matrix):
    cands = np.arange(40)
    hist = pattern_histogram(full_matrix, cands)
    b2 = D.pigeonhole_bound(hist)
    m = hist.sum(axis=1)
    groups = (hist > 0).sum(axis=1)
    g = int(np.argmax(groups))
    assert b2[g] == -(-10 * m[g] // min(243, 10 * groups[g]))
    assert ((b2 == 0) == (m == 0)).all()


def test_s5_pruning_run_logs_searched_moves(full_matrix):
    moves = D.s5_pruning_run({"random": [0], "wordle": [0]}, num_answers=3, matrix=full_matrix)
    assert set(moves.env) == {"random", "wordle"}
    assert (moves.b_size >= 2).all() and (moves.scored > 0).all()
    assert (moves.loc[moves.env == "wordle", "bound2_larger"] == -1).all()
    assert (moves.loc[moves.env == "random", "bound2_larger"] >= 0).all()
    s = D.pruning_summary(moves)
    assert s.Env.tolist() == ["random", "wordle"]


def test_pool_check_positions_match_the_recorded_run(full_matrix, words):
    sizes = [len(b) for b in positions(full_matrix, words)]
    assert sizes == [185, 22, 46, 108, 49, 471, 35, 444, 176, 75, 453, 106]


def test_summarize_pool_check():
    check = pd.DataFrame(
        {
            "position": [1, 1, 2, 2],
            "pool": ["exact", "100", "exact", "100"],
            "same_pick": [True, True, True, False],
            "regret": [0.0, 0.0, 0.0, 0.004],
            "time_s": [10.0, 1.0, 30.0, 2.0],
        }
    )
    s = summarize_pool_check(check).set_index("pool")
    assert s.index.tolist() == ["100", "exact"]
    assert s.loc["100", "same_pick_pct"] == 50 and s.loc["100", "max_regret"] == 0.004
    assert s.loc["exact", "mean_time_s"] == 20


def test_true_colour_of_a_lie_differs_from_shown(games):
    for r in games[("s2", "random")]:
        for t in r.turns:
            if t.lie_tile is not None:
                assert decode(t.true_row)[t.lie_tile] != t.lie_colour


def test_adversarial_rows_marks_ties(games, full_matrix):
    adv = D.adversarial_rows(games, full_matrix, ["s2"])
    lies_told = sum(t.lie_tile is not None for r in games[("s2", "adversarial")] for t in r.turns)
    assert len(adv) == lies_told
    assert set(adv.tile) <= {1, 2, 3, 4, 5} and adv.tied.dtype == bool
    assert D.adversarial_rows(games, full_matrix, ["s5"]).empty

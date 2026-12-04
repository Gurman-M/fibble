# Fibble solver

Search agents for **Fibble**, a Wordle variant where exactly one tile of every
feedback row is a lie. It contains five guessing
strategies (S1–S5), three environments to test them in, the experiments for performance analysis, and an interactive demo.

| Environment | Guesses | Feedback |
|---|---|---|
| `wordle` | 6 | honest (the control) |
| `random` | 8 | one tile per row changed to a different colour, chosen at random |
| `adversarial` | 8 | the one-tile lie that leaves the agent the most candidate answers |

In Fibble, every feedback row has exactly one wrong tile, and the player doesn't know
which one. So after each guess, the agent keeps every answer that would have given a row
one tile different from the row it saw. This set of possible answers is called **B**. It
always contains the real answer. A correct guess always shows five greens, with no lie.

## Setup

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.14 if needed).

```sh
uv sync
uv run fibble build-cache   # ~30 MB pattern matrix in cache/, built in a few seconds
```

The word lists in `data/` are the 2,315 Wordle answers and the 10,657 other allowed guesses,
for 12,972 guesses in all. Every command builds the cache on first use if it is missing.

## Demo

```sh
uv run fibble play                      # you guess; the game lies (random liar)
uv run fibble play --env adversarial    # ... or the adversarial liar
uv run fibble liar                      # you pick the answer and the lies; S4 guesses
uv run fibble liar --strategy s5        # ... against S5 instead
```

- **`play`.** Type a word to guess it. `hint` asks the agent (S4 by default, change it with
  `--hints`) for its pick, plus the top guesses by information with how many candidates each
  would leave. `left` shows how many answers are still possible, `quit` gives up.
- **`liar`.** On every row you see the true feedback and type the lie: `3y` (tile 3 to yellow),
  `5b` (tile 5 to grey), or a whole row such as `gybbg`. Type `?` to list all 10 legal lies and
  how many candidates each leaves, or `auto` to play the adversarial lie.
- Both games end with an **annotated trace**: the true rows, the lies, |B| after each row,
  and the row where each lie was *caught*: the first row after which all the remaining
  possible answers agree on which tile lied.

To replay any agent game:

```sh
uv run fibble trace --strategy s4 --env random --answer crane --seed 0
```

On Windows, set `PYTHONIOENCODING=utf-8` if the emoji rows don't print.

## Strategies

Each turn, a strategy picks one word from all 12,972 allowed guesses (S1 picks only from B).
A word outside B can't win this turn, but it can rule out more answers.

| | Strategy | How it picks a guess |
|---|---|---|
| S1 | Random | A random word from B. The baseline. |
| S2 | Max information | The guess whose feedback tells it the most about the answer, on average. The liar's random choice of tile is not counted as information. |
| S3 | Expected size | The guess that leaves the fewest possible answers, on average. |
| S4 | Lookahead | The guess that finishes the game in the fewest guesses, on average. It plans two guesses ahead (see below). |
| S5 | Minimax | The guess whose worst outcome leaves the fewest possible answers. It assumes that the liar always picks the most unhelpful lie. |

When two guesses score the same, S2–S5 prefer a guess that could be the answer.

### How S4 plans ahead

1. Take S2's 20 best guesses (the "beam").
2. For each one, go through every row that the game could show. For each row, assume
   that the next guess is S2's pick.
3. After those two guesses, estimate the rest of the game with **h(|B|)**: the average
   number of guesses that S2 needed from |B| possible answers in earlier games.
4. Play the guess with the lowest expected total.

### Speed-ups

- **S4, step 2** considers only S2's top 100 guesses plus the remaining answers, not all
  12,972. On 12 test positions, this changed the result by about 0.001 guesses and made
  S4 78–96× faster (median 88×). The full search is still available with `--pool exact`.
- **S4's h** is fitted on seeds 100–104, which the evaluation (seeds 0–4) never uses.
- **S4's first move** is the same in every game, so it is computed once and saved in
  `data/s4_openings.json`.
- **S5** skips guesses that cannot beat the best guess found so far. It gives the same
  result as checking every guess.

## Reproducing the results

The evaluation plays every strategy against all 2,315 answers. Against the random liar it
uses seeds 0–4, so 11,575 games per strategy; Wordle and the adversarial liar are
deterministic, so they use one seed. Each run writes `results/<strategy>_<env>.csv`, one
row per game.

```sh
# E1–E3: every strategy in every environment
for env in wordle random adversarial; do
  for s in s1 s2 s3 s4 s5; do
    uv run fibble run --strategy $s --env $env --workers 8
  done
done

# E4: S4 beam width (k = 20 is the default run above)
for k in 5 10 40; do
  uv run fibble s4-opening --env wordle --beam $k   # optional: precompute the opening
  uv run fibble s4-opening --env random --beam $k
  uv run fibble run --strategy s4 --beam $k --env wordle --workers 8
  uv run fibble run --strategy s4 --beam $k --env random --workers 8
done
```

S4 is the slow one: against the random liar it takes about 20 minutes with 10 workers.
The other strategies finish in a few minutes.

**Move times.** Running several workers at once, and reusing stored moves, both make move
times unreliable. The times in the report come from separate runs with one worker, the move
cache off, and 50 evenly spaced answers. The committed times were measured on a laptop with an
AMD Ryzen 5 8540U (6 cores), 14 GB of RAM, Windows 11, Python 3.14 and NumPy 2.5, using one
BLAS thread. Absolute times will differ on other machines; the ratios between strategies
should not change much.

```sh
T="--seeds 0 --sample 50 --workers 1 --no-cache --traces"
for env in wordle random adversarial; do
  for s in s1 s2 s3 s5; do
    uv run fibble run --strategy $s --env $env $T --out results/timing/${s}_${env}.csv
  done
  uv run fibble run --strategy s4 --env $env $T --out results/timing/s4-p100_${env}.csv
done
# and the same for s4 --beam 5/10/40 in wordle and random, named s4-k<k>-p100_<env>.csv
```

**Tables and figures:**

```sh
uv run fibble analyze
```

This writes `results/analysis/`:

- `summary.md`: the E1–E4 tables, the Wordle sanity check, and deeper analyses (pooled vs
  exact S4, information per row, |B| over the game, adversarial losses, S5 pruning, lie
  detection, S4 calibration, what the liars do).
- CSVs of every table, and every table as a LaTeX booktabs file in `tex/`.
- The figures as PNGs and as vector PDFs sized for a 6.5 in text width.
- `traces.md`: annotated example games.

Some sections need extra inputs. Sections built from traces need the runs above to be
repeated with `--traces`. The other two inputs each come from their own command:

```sh
uv run fibble s5-pruning --workers 8   # results/s5_pruning.csv, about 4 minutes
uv run fibble pool-check               # results/s4_pool_check.csv, about 20 minutes
```

**How the numbers are calculated.**

- A lost game counts as (guess limit + 1) guesses.
- The 95% confidence intervals are bootstrapped over answers.
- Strategies are compared on the same (answer, seed) games, so each comparison is paired.
- `analyze` reads only files named exactly `<strategy>_<env>.csv`. Test runs made with
  `--limit` or `--sample` are never included.

**Refitting** (only needed if the word lists or S2 change):

```sh
uv run fibble fit-h --env random --workers 8    # data/h_fibble.json
uv run fibble fit-h --env wordle                # data/h_wordle.json
uv run fibble s4-opening --env random           # data/s4_openings.json
uv run fibble s4-opening --env wordle
```

## Results in brief

Mean guesses (lower is better) over all 2,315 answers. The `random` column averages five
seeds. The adversarial column also shows the win rate, because some of those games are lost.

| Strategy | Wordle | Fibble, random liar | Fibble, adversarial liar |
|---|---|---|---|
| S1 random | 4.093 | 5.073 | 7.989 (54.38% won) |
| S2 max information | 3.463 | 4.539 | 6.935 (97.54% won) |
| S3 expected size | 3.482 | 4.512 | 6.797 (97.49% won) |
| S4 beam expectimax | **3.426** | **4.477** | 6.876 (97.45% won) |
| S5 minimax | 3.517 | 4.562 | **6.790** (98.96% won) |

**Sanity check.** The proven optimum for Wordle with this guess list is 7,920 total guesses,
a mean of 3.4212. S4 uses 7,932, 0.15% above it. S2 uses 8,018.

The full tables with confidence intervals are in `results/analysis/summary.md`.

## Code layout

```
src/fibble/
  words.py, patterns.py, matrix.py   word lists; feedback rows (codes 0-242); cached 12,972 x 2,315 matrix
  belief.py                          B and its update (one tile off in Fibble, exact in Wordle)
  env.py                             the game loop, the three liars, GameRecord
  scoring.py                         vectorized per-guess statistics shared by S2-S5
  strategies/                        S1-S5 (base.py has the Strategy interface)
  heuristic.py, openings.py          S4's fitted h(|B|) and opening book
  harness.py                         batch runs: CSV rows and JSONL traces, multiprocessing
  analysis.py, plots.py, traces.py   tables, figures, annotated traces
  play.py                            the interactive demo
  cli.py                             the `fibble` command
tests/                               pytest suite
```

## Tests

```sh
uv run pytest        # ~1.5 minutes
uv run ruff check src tests
```
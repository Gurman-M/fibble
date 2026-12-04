# Results

Mean guesses count a loss as the guess limit + 1 (7 in Wordle, 9 in Fibble).
95% CIs are bootstraps over answers; Δ columns are paired differences.
Move times come from single-worker, no-cache runs on a sample of answers (results/timing); "–" means no timing run.
Every table is also in tex/ as a LaTeX booktabs tabular; every figure also as a PDF.

## E1: strategy comparison

### Wordle (no lies)

| Strategy | Win % | Mean guesses [95% CI] | Mean when won | Worst win | Losses | Δ vs best [95% CI] | Opening move | Later moves |
|---|---|---|---|---|---|---|---|---|
| S1 random | 97.84 | 4.093 [4.050, 4.135] | 4.029 | 6 | 50 | +0.667 [+0.617, +0.713] | 8 µs | 6 µs |
| S2 max information | 100.00 | 3.463 [3.438, 3.488] | 3.463 | 6 | 0 | +0.037 [+0.009, +0.065] | 269 ms | 15 ms |
| S3 expected size | 100.00 | 3.482 [3.458, 3.504] | 3.482 | 5 | 0 | +0.055 [+0.026, +0.084] | 266 ms | 15 ms |
| S4 beam expectimax | 100.00 | 3.426 [3.404, 3.453] | 3.426 | 6 | 0 | best | 696 ms | 29 ms |
| S5 minimax | 100.00 | 3.517 [3.493, 3.541] | 3.517 | 5 | 0 | +0.091 [+0.061, +0.121] | 256 ms | 8.7 ms |

### Fibble, random liar

| Strategy | Win % | Mean guesses [95% CI] | Mean when won | Worst win | Losses | Δ vs best [95% CI] | Opening move | Later moves |
|---|---|---|---|---|---|---|---|---|
| S1 random | 99.48 | 5.073 [5.050, 5.096] | 5.052 | 8 | 60 | +0.596 [+0.568, +0.624] | 8 µs | 6 µs |
| S2 max information | 100.00 | 4.539 [4.520, 4.559] | 4.539 | 7 | 0 | +0.062 [+0.043, +0.082] | 283 ms | 38 ms |
| S3 expected size | 100.00 | 4.512 [4.492, 4.532] | 4.512 | 8 | 0 | +0.035 [+0.015, +0.056] | 280 ms | 37 ms |
| S4 beam expectimax | 100.00 | 4.477 [4.458, 4.498] | 4.477 | 8 | 0 | best | 3.6 s | 387 ms |
| S5 minimax | 100.00 | 4.562 [4.541, 4.582] | 4.562 | 8 | 0 | +0.084 [+0.064, +0.104] | 272 ms | 21 ms |

### Fibble, adversarial liar

| Strategy | Win % | Mean guesses [95% CI] | Mean when won | Worst win | Losses | Δ vs best [95% CI] | Opening move | Later moves |
|---|---|---|---|---|---|---|---|---|
| S1 random | 54.38 | 7.989 [7.938, 8.039] | 7.141 | 8 | 1056 | +1.199 [+1.140, +1.259] | 10 µs | 6 µs |
| S2 max information | 97.54 | 6.935 [6.903, 6.969] | 6.883 | 8 | 57 | +0.145 [+0.103, +0.186] | 285 ms | 46 ms |
| S3 expected size | 97.49 | 6.797 [6.761, 6.834] | 6.741 | 8 | 58 | +0.007 [-0.035, +0.048] | 284 ms | 45 ms |
| S4 beam expectimax | 97.45 | 6.876 [6.838, 6.914] | 6.820 | 8 | 59 | +0.086 [+0.042, +0.133] | 3.6 s | 527 ms |
| S5 minimax | 98.96 | 6.790 [6.759, 6.822] | 6.767 | 8 | 24 | best | 271 ms | 29 ms |

## E2: cost of lying (Fibble minus Wordle, paired by answer)

| Strategy | Wordle | Random liar: cost [95% CI] | Adversarial liar: cost [95% CI] |
|---|---|---|---|
| S1 random | 4.093 | +0.980 [+0.936, +1.023] | +3.896 [+3.832, +3.957] |
| S2 max information | 3.463 | +1.076 [+1.055, +1.099] | +3.472 [+3.434, +3.509] |
| S3 expected size | 3.482 | +1.031 [+1.008, +1.053] | +3.316 [+3.276, +3.356] |
| S4 beam expectimax | 3.426 | +1.051 [+1.027, +1.074] | +3.450 [+3.407, +3.491] |
| S5 minimax | 3.517 | +1.044 [+1.018, +1.070] | +3.273 [+3.236, +3.310] |

## E3: robustness (cross-play)

Regret is the paired difference in mean guesses to the best strategy for that liar.

| Strategy | Models | random: win % | random: mean | random: regret | adversarial: win % | adversarial: mean | adversarial: regret |
|---|---|---|---|---|---|---|---|
| S1 random | none | 99.48 | 5.073 (#5) | +0.596 [+0.568, +0.624] | 54.38 | 7.989 (#5) | +1.199 [+1.140, +1.259] |
| S2 max information | random liar | 100.00 | 4.539 (#3) | +0.062 [+0.043, +0.082] | 97.54 | 6.935 (#4) | +0.145 [+0.103, +0.186] |
| S3 expected size | random liar | 100.00 | 4.512 (#2) | +0.035 [+0.015, +0.056] | 97.49 | 6.797 (#2) | +0.007 [-0.035, +0.048] |
| S4 beam expectimax | random liar | 100.00 | 4.477 (#1) | best | 97.45 | 6.876 (#3) | +0.086 [+0.042, +0.133] |
| S5 minimax | worst case | 100.00 | 4.562 (#4) | +0.084 [+0.064, +0.104] | 98.96 | 6.790 (#1) | best |

## E4: S4 beam width

| Env | k | Win % | Mean guesses [95% CI] | Δ vs k=20 [95% CI] | Opening move | Later moves |
|---|---|---|---|---|---|---|
| Wordle (no lies) | 5 | 100.00 | 3.427 [3.404, 3.451] | +0.000 [-0.025, +0.025] | 405 ms | 22 ms |
| Wordle (no lies) | 10 | 100.00 | 3.426 [3.404, 3.451] | -0.000 [-0.004, +0.003] | 494 ms | 23 ms |
| Wordle (no lies) | 20 | 100.00 | 3.426 [3.404, 3.453] | – | 696 ms | 29 ms |
| Wordle (no lies) | 40 | 100.00 | 3.426 [3.403, 3.452] | +0.000 [-0.005, +0.005] | 1.1 s | 39 ms |
| Fibble, random liar | 5 | 100.00 | 4.494 [4.474, 4.513] | +0.017 [-0.003, +0.035] | 1.2 s | 126 ms |
| Fibble, random liar | 10 | 100.00 | 4.483 [4.463, 4.503] | +0.006 [-0.015, +0.026] | 2.0 s | 210 ms |
| Fibble, random liar | 20 | 100.00 | 4.477 [4.458, 4.498] | – | 3.6 s | 387 ms |
| Fibble, random liar | 40 | 100.00 | 4.468 [4.448, 4.489] | -0.009 [-0.014, -0.004] | 6.7 s | 707 ms |

## Sanity check: Wordle vs the proven optimum

The best possible Wordle strategy needs 7920 guesses in total over the 2,315 answers (mean 3.4212) [1, 2].

| Strategy | Total guesses | Mean | Above optimum | Gap |
|---|---|---|---|---|
| S1 random | 9475 | 4.0929 | +1555 (+0.6717) | 19.63% |
| S2 max information | 8018 | 3.4635 | +98 (+0.0423) | 1.24% |
| S3 expected size | 8060 | 3.4816 | +140 (+0.0605) | 1.77% |
| S4 beam expectimax | 7932 | 3.4263 | +12 (+0.0052) | 0.15% |
| S5 minimax | 8142 | 3.5171 | +222 (+0.0959) | 2.80% |

## Validation: S4's restricted follow-up search (M = 100) vs exact

The same 100 random-liar games (first 100 answers, seed 0) played with both settings.

| S4 follow-up | Games | Win % | Mean guesses [95% CI] |
|---|---|---|---|
| exact follow-up | 100 | 100.0 | 4.220 [4.080, 4.370] |
| pooled (M = 100) | 100 | 100.0 | 4.220 [4.090, 4.360] |

| Measure | Value |
|---|---|
| Paired difference, pooled − exact [95% CI] | +0.000 [-0.130, +0.120] |
| Largest per-game difference | 2 guesses |
| Games with a different guess count | 22 of 100 |
| Same pick, all shared moves | 297 of 337 (88.1%) |
| Same pick, shared moves with \|B\| ≥ 3 | 249 of 289 (86.2%) |
| Games with identical guesses throughout | 60 of 100 |

On 12 fixed mid-game Fibble positions (|B| from 22 to 471; `fibble pool-check`). Regret = exact E of the pooled pick minus exact E of the exact pick, in guesses.

| Follow-up pool M | Same pick as exact | Mean regret | Max regret | Time per move |
|---|---|---|---|---|
| 100 | 75% | 0.0012 | 0.0080 | 0.81 s |
| 300 | 75% | 0.0011 | 0.0080 | 1.64 s |
| 1000 | 83% | 0.0004 | 0.0050 | 5.73 s |
| exact | 100% | 0.0000 | 0.0000 | 72.23 s |

## Information per row

Mutual information I(answer; row | opener) at the start of the game; Fibble uses the random-liar model.

| Opener | Wordle bits | Fibble bits | Fibble / Wordle |
|---|---|---|---|
| SOARE | 5.886 | 3.696 | 0.63 |
| SALET | 5.835 | 3.629 | 0.62 |
| SLATE | 5.856 | 3.651 | 0.62 |
| ROATE | 5.883 | 3.690 | 0.63 |
| RAISE | 5.878 | 3.670 | 0.62 |

Mean bits per row, log2(|B| before / |B| after), over all rows except the winning one.

| Strategy | Wordle | Random liar | Adversarial liar |
|---|---|---|---|
| S1 random | 3.39 | 2.55 | 1.38 |
| S2 max information | 4.44 | 3.07 | 1.81 |
| S3 expected size | 4.40 | 3.07 | 1.80 |
| S4 beam expectimax | 4.49 | 3.08 | 1.79 |
| S5 minimax | 4.34 | 3.04 | 1.84 |

**In one sentence:** a Fibble row (random liar) is worth 3.08 bits to S4 vs 4.49 in Wordle (69%); the best opener gives 3.70 bits (SOARE) in Fibble vs 5.89 (SOARE) in Wordle.

## Adversarial losses

S1 (random baseline) loses 1056 games; they are not listed.

| Strategy | Lost | \|B\| at the end: median (range) | Lost answers |
|---|---|---|---|
| S2 max information | 57 | 1 (1–1) | BOOBY, COWER, CRIMP, CURVY, DILLY, DIMLY, FLACK, FOYER, FRIED, GAYLY, GLOSS, GLOVE, GOOFY, HARSH, HASTE, HOVER, HUSKY, HUSSY, JOKER, LEMUR, LOWLY, MAIZE, MERGE, MILKY, MOVER, MOWER, NINNY, OCTET, OFFER, PADDY, PAYER, PRIVY, RAZOR, RIVER, RODEO, ROGER, ROVER, ROWER, SHUSH, SHYLY, SIXTY, SLOSH, SLOTH, SNEER, SPOOL, TACKY, TASTE, TOOTH, TOWEL, VERGE, VOTER, WAIVE, WASTE, WATCH, WILLY, WINCH, YOUTH |
| S3 expected size | 58 | 1 (1–2) | ATTIC, CRAZE, ENJOY, GAUNT, GIDDY, GRADE, GREEN, JAUNT, JELLY, JOKER, KNOCK, LEGGY, LOOPY, LOWLY, LUMPY, MAMMA, MELEE, MOWER, MUSKY, NERDY, PATCH, PAYEE, PIXIE, PIZZA, POKER, PREEN, PUFFY, PULPY, QUIRK, RENEW, RIGID, ROTOR, SEVER, SISSY, SOGGY, STEEP, SWOON, TAFFY, TAUNT, THEIR, THESE, TIGER, TIMER, TIMID, TWINE, UNIFY, VALVE, VAUNT, VERGE, VIRUS, VOTER, WATCH, WHARF, WHIRL, WHOSE, WIDTH, WOOER, WOVEN |
| S4 beam expectimax | 59 | 1 (1–2) | BITTY, CAVIL, CLICK, DRIER, DRIVE, DUMMY, EDIFY, ESTER, EVOKE, FLAKE, FLUFF, FREED, GAUNT, GIPSY, GOLEM, HATCH, HAUNT, HOVER, HURRY, HUSKY, JOLLY, KAYAK, KITTY, LARVA, LEASE, LOOPY, LOWLY, MANGA, MATCH, MURKY, MUSKY, OFFER, PIXIE, POKER, POLYP, PRIZE, RARER, REFER, ROGER, ROVER, RUDDY, SKIER, TAUNT, TAWNY, TOOTH, TRUNK, TUBER, TWEED, TYING, ULCER, URINE, USURP, VIGIL, WAFER, WATCH, WAVER, WISPY, WOOLY, WORSE |
| S5 minimax | 24 | 1 (1–1) | FOUND, FRISK, GAWKY, GOODY, HATCH, HOLLY, LOBBY, LOWLY, MOUSE, MOVER, PATTY, POUND, PULPY, TAPER, TATTY, TAUNT, VALVE, VAUNT, WATER, WOODY, WOOLY, WOOZY, WOUND, YOUNG |

In 193 of 198 losses by S2–S5, |B| = 1 after the last guess: the agent knew the answer but had no guess left.

Answers lost by both strategies (diagonal: each strategy's total).

| Strategy | S1 | S2 | S3 | S4 | S5 |
|---|---|---|---|---|---|
| S1 random | 1056 | 26 | 30 | 29 | 11 |
| S2 max information | 26 | 57 | 6 | 8 | 2 |
| S3 expected size | 30 | 6 | 58 | 8 | 5 |
| S4 beam expectimax | 29 | 8 | 8 | 59 | 4 |
| S5 minimax | 11 | 2 | 5 | 4 | 24 |

Each lost answer's largest *family*: answers that match it in 4 of 5 positions (e.g. _ATCH). One row can split such a family only a few ways, and a lie can keep any member alive. Below: the 24 answers lost by two or more of S2–S5 (all 170 are in adversarial_lost_answers.csv).

| Answer | Family | Family size | Lost by |
|---|---|---|---|
| LOWLY | _OWLY | 1 | S2 S3 S4 S5 |
| WATCH | _ATCH | 7 | S2 S3 S4 |
| TAUNT | _AUNT | 6 | S3 S4 S5 |
| HATCH | _ATCH | 7 | S4 S5 |
| MOWER | _OWER | 7 | S2 S3 |
| GAUNT | _AUNT | 6 | S3 S4 |
| VAUNT | _AUNT | 6 | S3 S5 |
| HOVER | _OVER | 5 | S2 S4 |
| MOVER | _OVER | 5 | S2 S5 |
| ROVER | _OVER | 5 | S2 S4 |
| HUSKY | _USKY | 3 | S2 S4 |
| MUSKY | _USKY | 3 | S3 S4 |
| POKER | PO_ER | 3 | S3 S4 |
| ROGER | RO_ER | 3 | S2 S4 |
| TOOTH | _OOTH | 3 | S2 S4 |
| VALVE | _ALVE | 3 | S3 S5 |
| VERGE | VER_E | 3 | S2 S3 |
| WOOLY | WOO_Y | 3 | S4 S5 |
| JOKER | _OKER | 2 | S2 S3 |
| PULPY | PU_PY | 2 | S3 S5 |
| LOOPY | _OOPY | 1 | S3 S4 |
| OFFER | _FFER | 1 | S2 S4 |
| PIXIE | _IXIE | 1 | S3 S4 |
| VOTER | _OTER | 1 | S2 S3 |

Families (size ≥ 4) with the most lost answers among S2–S5: _AUNT (5), _ATCH (4), _OWER (3), _OVER (3), _OUND (3), _ASTE (3), _ILLY (2), _ATTY (2).

| Answers | Count | Median family size | Family size ≥ 5 |
|---|---|---|---|
| All answers | 2315 | 2 | 7% |
| Lost by S2–S5 (any) | 170 | 2 | 18% |
| Lost by S5 | 24 | 4 | 46% |

Paired win-rate difference against the adversarial liar (S5 minus each).

| Comparison | Win % difference [95% CI] |
|---|---|
| S5 − S1 | +44.58 [+42.55, +46.70] |
| S5 − S2 | +1.43 [+0.73, +2.16] |
| S5 − S3 | +1.47 [+0.78, +2.20] |
| S5 − S4 | +1.51 [+0.78, +2.25] |

## S5 pruning

Guesses S5 scores exactly per move (of 12,972), over every move with |B| ≥ 2 in its full runs. Bound 2 is the dropped pigeonhole bound; see `strategies/minimax.py`.

| Env | Searched moves | Scored per move: mean | median | max | Mean % of all guesses | Moves where bound 2 is larger for some guess | Guesses where bound 2 is larger |
|---|---|---|---|---|---|---|---|
| wordle | 6246 | 748 | 256 | 9728 | 5.8% | n/a (exact in Wordle) | – |
| random | 44087 | 6220 | 5376 | 12800 | 47.9% | 0 | 0.0000% |
| adversarial | 14342 | 6936 | 6912 | 12800 | 53.5% | 0 | 0.0000% |

## Lie detection

When each lie is caught: the first row after which every remaining candidate agrees on which tile lied. Share of all lies; the mean counts only lies caught before the win.

| Strategy | Liar | Lies | same row (%) | 1 row later (%) | 2 rows later (%) | 3+ rows later (%) | only by the win (%) | never (lost) (%) | Mean rows to catch |
|---|---|---|---|---|---|---|---|---|---|
| S1 random | Adversarial liar | 16179 | 11.2 | 9.6 | 9.1 | 27.4 | 25.0 | 17.7 | 2.59 |
| S1 random | Random liar | 47144 | 34.7 | 28.5 | 17.6 | 9.9 | 9.3 | 0.0 | 1.06 |
| S2 max information | Adversarial liar | 13740 | 17.8 | 15.8 | 15.6 | 36.7 | 14.1 | 0.0 | 2.23 |
| S2 max information | Random liar | 40967 | 31.7 | 36.4 | 18.9 | 6.2 | 6.7 | 0.0 | 1.00 |
| S3 expected size | Adversarial liar | 13421 | 15.3 | 11.9 | 12.8 | 29.6 | 30.4 | 0.1 | 2.21 |
| S3 expected size | Random liar | 40656 | 31.6 | 35.3 | 18.1 | 5.9 | 9.1 | 0.0 | 0.99 |
| S4 beam expectimax | Adversarial liar | 13603 | 16.1 | 14.5 | 13.7 | 33.8 | 21.9 | 0.0 | 2.27 |
| S4 beam expectimax | Random liar | 40249 | 30.3 | 34.2 | 19.0 | 6.7 | 9.8 | 0.0 | 1.03 |
| S5 minimax | Adversarial liar | 13404 | 17.5 | 15.9 | 15.0 | 33.0 | 18.6 | 0.0 | 2.11 |
| S5 minimax | Random liar | 41225 | 33.6 | 35.5 | 18.2 | 5.7 | 7.0 | 0.0 | 0.97 |

## S4 calibration

S4's own prediction E(opener) assumes a random liar and no guess limit. It is close in Wordle and against the random liar, but far too optimistic against the adversary.

| Env | Opener | Model | Predicted E(opener) | Measured mean [95% CI] | Measured − predicted | Mean when won |
|---|---|---|---|---|---|---|
| wordle | SLATE | no lies | 3.504 | 3.426 [3.404, 3.453] | -0.078 | 3.426 |
| random | SLATE | random liar | 4.548 | 4.477 [4.458, 4.498] | -0.071 | 4.477 |
| adversarial | SLATE | random liar | 4.548 | 6.876 [6.838, 6.914] | +2.328 | 6.820 |

## What the liars do

Share of lies by colour change and by tile, pooled over S2–S5's games. The random liar picks uniformly among each row's 10 lies, so its column shows what rows allow.

In 24.9% of adversarial rows several lies tie for the most candidates left; ties go to the first lie in order (tile 1 first). The last column leaves those rows out, so it shows the adversary's real preferences.

| True → shown | Random liar | Adversarial liar | Adversarial, untied rows |
|---|---|---|---|
| grey → yellow | 28.3% | 13.0% | 5.5% |
| grey → green | 27.8% | 4.1% | 3.1% |
| yellow → grey | 11.5% | 41.0% | 45.5% |
| yellow → green | 11.4% | 5.7% | 6.2% |
| green → grey | 10.6% | 29.9% | 32.7% |
| green → yellow | 10.5% | 6.3% | 7.1% |

| Tile | Random liar | Adversarial liar | Adversarial, untied rows |
|---|---|---|---|
| 1 | 19.9% | 30.7% | 19.3% |
| 2 | 20.0% | 20.8% | 21.4% |
| 3 | 20.1% | 17.4% | 19.9% |
| 4 | 19.9% | 15.8% | 19.3% |
| 5 | 20.2% | 15.4% | 20.1% |

## References

1. A. Selby, "The best strategies for Wordle", 2022. https://sonorouschocolate.com/notes/index.php/The_best_strategies_for_Wordle
2. D. Bertsimas and A. Paskov, "An Exact Solution to Wordle", *Operations Research* 73(3):1384–1394, 2025. https://doi.org/10.1287/opre.2022.0434

## Figures

![e1_means](e1_means.png)
![histograms](histograms.png)
![e2_cost_of_lying](e2_cost_of_lying.png)
![e4_beam_sweep](e4_beam_sweep.png)
![b_trajectory](b_trajectory.png)
![h_curves](h_curves.png)

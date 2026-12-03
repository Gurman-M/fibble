# Results

Mean guesses count a loss as the guess limit + 1 (7 in Wordle, 9 in Fibble).
95% CIs are bootstraps over answers; Δ columns are paired differences.
Move times come from single-worker, no-cache runs on a sample of answers (results/timing); "–" means no timing run.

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

The best possible Wordle strategy needs 7920 guesses in total over the 2,315 answers (mean 3.4212).

| Strategy | Total guesses | Mean | Above optimum | Gap |
|---|---|---|---|---|
| S1 random | 9475 | 4.0929 | +1555 (+0.6717) | 19.63% |
| S2 max information | 8018 | 3.4635 | +98 (+0.0423) | 1.24% |
| S3 expected size | 8060 | 3.4816 | +140 (+0.0605) | 1.77% |
| S4 beam expectimax | 7932 | 3.4263 | +12 (+0.0052) | 0.15% |
| S5 minimax | 8142 | 3.5171 | +222 (+0.0959) | 2.80% |

## Figures

![e1_means](e1_means.png)
![histograms](histograms.png)
![e2_cost_of_lying](e2_cost_of_lying.png)
![e4_beam_sweep](e4_beam_sweep.png)

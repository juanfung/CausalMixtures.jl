# Coverage summary: `bench/cov_t1b_mixture.csv`

Rules: `docs/briefs/coverage_tiers_brief.md`; definitions in the header of `bench/coverage_summary.jl`. Coverage is of the population truth unless marked sample; se = sqrt(0.95 · 0.05 / reps). Flag `*`: below 0.95 − 2 se; `c`: at or above 0.99. Stuck, trapped and converged are per rep, repeated on the three estimand rows.

## Per cell and estimand

| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | estimand | reps | cover pop ± se | cover sample | width | bias | RMSE | int. score | med R-hat | med ESS | stuck | trapped | trapped 6d | converged: n, cover | flag | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1b | mixture | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | pate | 100 | 1.000 ± 0.022 | 0.990 | 0.2145 | -0.0184 | 0.0482 | 0.2145 | 1.013 | 308 | 0.07 | 0.00 | 0.00 | 69, 1.000 | c |  |
| 1b | mixture | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patt | 100 | 0.940 ± 0.022 | 0.920 | 0.3767 | -0.0425 | 0.0955 | 0.4461 | 1.005 | 808 | 0.07 | 0.00 | 0.00 | 69, 0.942 |  |  |
| 1b | mixture | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patu | 100 | 0.990 ± 0.022 | 1.000 | 0.1965 | +0.0002 | 0.0336 | 0.1990 | 1.030 | 108 | 0.07 | 0.00 | 0.00 | 69, 0.986 | c |  |

## Per cell: time and fit

Seconds per rep (one process, all chains and effects), separated share, clusters with ≥ 5% of units, and the posterior Σ scale r (data value).

| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | reps | s/rep mean | s/rep max | sep | k (≥ 5%) | r1, r0 post (data) | median F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1b | mixture | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | 100 | 531 | 577 | 0.005 | 3.01 | 0.011, 0.001 (0.010, 0.500) | 210.1 |

## Seconds per rep per tier

| tier | cells | reps | mean | max |
|---|---|---|---|---|
| 1b | 1 | 100 | 531 | 577 |

## Tier 1b: mixture, n = 2000, r2 = 0.95 under the current defaults

Tier 1 rows: `bench/coverage_tier1_n2000*.csv`, prior hier (move none, hold 0, M = 6000). Descriptive only: the arms differ in move, hold and M at once.

Cell: move = all, hold = auto, M = 12000; 100 reps.

| measure | this arm | Wilson 95% | tier 1 (paired reps) |
|---|---|---|---|
| stuck | 7/100 = 0.07 | 0.03–0.14 | 72/100 |
| trapped | 0/100 = 0.00 | 0.00–0.04 | NA (no per-chain columns) |
| trapped 6d | 0/100 = 0.00 | 0.00–0.04 | NA (no per-chain columns) |
| cover pate | 100/100 = 1.000 | 0.963–1.000 | 99/100 = 0.990 |
| cover patt | 94/100 = 0.940 | 0.875–0.972 | 93/100 = 0.930 |
| cover patu | 99/100 = 0.990 | 0.946–0.998 | 100/100 = 1.000 |

Paired with tier 1: 100 of 100 reps; seeds and sample truths equal tier 1's: yes.

McNemar, population coverage, per estimand (b = tier 1 covers and this arm does not, c = the reverse; exact two-sided p):

| estimand | both | tier 1 only (b) | this arm only (c) | neither | p |
|---|---|---|---|---|---|
| pate | 99 | 0 | 1 | 0 | 1.000 |
| patt | 93 | 0 | 1 | 6 | 1.000 |
| patu | 99 | 1 | 0 | 0 | 1.000 |


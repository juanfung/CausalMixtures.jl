# Coverage summary: `bench/cov_t2_misspec.csv`

Rules: `docs/briefs/coverage_tiers_brief.md`; definitions in the header of `bench/coverage_summary.jl`. Coverage is of the population truth unless marked sample; se = sqrt(0.95 · 0.05 / reps). Flag `*`: below 0.95 − 2 se; `c`: at or above 0.99. Stuck, trapped and converged are per rep, repeated on the three estimand rows.

## Per cell and estimand

| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | estimand | reps | cover pop ± se | cover sample | width | bias | RMSE | int. score | med R-hat | med ESS | stuck | trapped | trapped 6d | converged: n, cover | flag | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | roy | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | pate | 60 | 1.000 ± 0.028 | 1.000 | 0.1697 | -0.0009 | 0.0344 | 0.1697 | 1.005 | 748 | 0.00 | 0.00 | 0.00 | 60, 1.000 | c |  |
| 2 | roy | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | patt | 60 | 0.950 ± 0.028 | 0.950 | 0.1452 | +0.0030 | 0.0365 | 0.1618 | 1.003 | 1191 | 0.00 | 0.00 | 0.00 | 60, 0.950 |  |  |
| 2 | roy | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | patu | 60 | 1.000 ± 0.028 | 1.000 | 0.2664 | -0.0060 | 0.0555 | 0.2664 | 1.005 | 639 | 0.00 | 0.00 | 0.00 | 60, 1.000 | c |  |
| 2 | roy | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | pate | 60 | 0.933 ± 0.028 | 0.950 | 0.0377 | -0.0005 | 0.0096 | 0.0482 | 1.003 | 908 | 0.00 | 0.00 | 0.00 | 60, 0.933 |  |  |
| 2 | roy | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patt | 60 | 0.783 ± 0.028 | 0.967 | 0.0322 | -0.0004 | 0.0110 | 0.0512 | 1.002 | 1323 | 0.00 | 0.00 | 0.00 | 60, 0.783 | * | model problem, under-covered (converged: bias -0.0004, median half-width 0.0160) |
| 2 | roy | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patu | 60 | 0.967 ± 0.028 | 0.983 | 0.0590 | -0.0012 | 0.0149 | 0.0615 | 1.004 | 748 | 0.00 | 0.00 | 0.00 | 60, 0.967 |  |  |
| 2 | skewed | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | pate | 60 | 0.967 ± 0.028 | 0.983 | 0.2172 | -0.0006 | 0.0419 | 0.2373 | 1.012 | 348 | 0.00 | 0.00 | 0.00 | 57, 0.982 |  |  |
| 2 | skewed | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | patt | 60 | 0.967 ± 0.028 | 0.983 | 0.1622 | +0.0030 | 0.0339 | 0.1827 | 1.004 | 1001 | 0.00 | 0.00 | 0.00 | 57, 0.965 |  |  |
| 2 | skewed | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | patu | 60 | 0.983 ± 0.028 | 0.983 | 0.3485 | -0.0028 | 0.0652 | 0.3715 | 1.014 | 289 | 0.00 | 0.00 | 0.00 | 57, 0.982 |  |  |
| 2 | skewed | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | pate | 60 | 0.933 ± 0.028 | 0.983 | 0.0467 | -0.0005 | 0.0118 | 0.0557 | 1.010 | 610 | 0.05 | 0.00 | 0.00 | 50, 0.980 |  |  |
| 2 | skewed | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patt | 60 | 0.833 ± 0.028 | 0.950 | 0.0363 | +0.0003 | 0.0136 | 0.0732 | 1.004 | 1260 | 0.05 | 0.00 | 0.00 | 50, 0.800 | * | model problem, under-covered (converged: bias +0.0015, median half-width 0.0180) |
| 2 | skewed | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patu | 60 | 0.950 ± 0.028 | 0.967 | 0.0741 | -0.0016 | 0.0172 | 0.0928 | 1.013 | 544 | 0.05 | 0.00 | 0.00 | 50, 1.000 |  |  |

## Per cell: time and fit

Seconds per rep (one process, all chains and effects), separated share, clusters with ≥ 5% of units, and the posterior Σ scale r (data value).

| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | reps | s/rep mean | s/rep max | sep | k (≥ 5%) | r1, r0 post (data) | median F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | roy | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | 60 | 579 | 676 | 0.000 | 1.11 | 0.221, 0.130 (0.216, 0.103) | 256.8 |
| 2 | roy | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | 60 | 528 | 563 | 0.000 | 1.01 | 0.031, 0.014 (0.017, 0.010) | 257.7 |
| 2 | skewed | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | 60 | 669 | 844 | 0.002 | 3.07 | 0.190, 0.103 (0.250, 0.114) | 305.4 |
| 2 | skewed | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | 60 | 565 | 636 | 0.000 | 2.06 | 0.026, 0.013 (0.020, 0.010) | 306.7 |

## Seconds per rep per tier

| tier | cells | reps | mean | max |
|---|---|---|---|---|
| 2 | 4 | 240 | 585 | 844 |

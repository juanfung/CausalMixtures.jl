# Coverage summary: `bench/cov_t3_realistic.csv`

Rules: `docs/briefs/coverage_tiers_brief.md`; definitions in the header of `bench/coverage_summary.jl`. Coverage is of the population truth unless marked sample; se = sqrt(0.95 · 0.05 / reps). Flag `*`: below 0.95 − 2 se; `c`: at or above 0.99. Stuck, trapped and converged are per rep, repeated on the three estimand rows.

## Per cell and estimand

| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | estimand | reps | cover pop ± se | cover sample | width | bias | RMSE | int. score | med R-hat | med ESS | stuck | trapped | trapped 6d | converged: n, cover | flag | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | gaussian | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | pate | 50 | 0.940 ± 0.031 | 0.960 | 0.1025 | -0.0021 | 0.0227 | 0.1223 | 1.004 | 810 | 0.02 | 0.00 | 0.00 | 48, 0.938 |  | tier 3: not a finding |
| 3 | gaussian | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | patt | 50 | 0.920 ± 0.031 | 0.960 | 0.1102 | -0.0072 | 0.0288 | 0.1334 | 1.003 | 1376 | 0.02 | 0.00 | 0.00 | 48, 0.917 |  | tier 3: not a finding |
| 3 | gaussian | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | patu | 50 | 0.980 ± 0.031 | 0.980 | 0.1548 | +0.0015 | 0.0332 | 0.1660 | 1.006 | 652 | 0.02 | 0.00 | 0.00 | 48, 0.979 |  | tier 3: not a finding |
| 3 | mixture | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | pate | 50 | 0.940 ± 0.031 | 0.940 | 0.1213 | -0.0217 | 0.0345 | 0.1602 | 1.010 | 476 | 0.02 | 0.00 | 0.00 | 48, 0.938 |  | tier 3: not a finding |
| 3 | mixture | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | patt | 50 | 0.880 ± 0.031 | 0.940 | 0.1180 | -0.0092 | 0.0347 | 0.1499 | 1.004 | 936 | 0.02 | 0.00 | 0.00 | 48, 0.875 | *, marginal | tier 3: not a finding; model problem, under-covered (converged: bias -0.0094, median half-width 0.0587) |
| 3 | mixture | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | patu | 50 | 0.960 ± 0.031 | 0.960 | 0.1870 | -0.0317 | 0.0478 | 0.2124 | 1.012 | 409 | 0.02 | 0.00 | 0.00 | 48, 0.958 |  | tier 3: not a finding |

## Per cell: time and fit

Seconds per rep (one process, all chains and effects), separated share, clusters with ≥ 5% of units, and the posterior Σ scale r (data value).

| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | reps | s/rep mean | s/rep max | sep | k (≥ 5%) | r1, r0 post (data) | median F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | gaussian | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | 50 | 523 | 591 | 0.000 | 1.31 | 0.181, 0.189 (0.145, 0.143) | 266.4 |
| 3 | mixture | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | 50 | 584 | 747 | 0.001 | 1.92 | 0.170, 0.175 (0.141, 0.145) | 243.6 |

## Seconds per rep per tier

| tier | cells | reps | mean | max |
|---|---|---|---|---|
| 3 | 2 | 100 | 553 | 747 |

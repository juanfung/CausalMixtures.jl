# Coverage summary: `bench/cov_t4_weakiv.csv`

Rules: `docs/briefs/coverage_tiers_brief.md`; definitions in the header of `bench/coverage_summary.jl`. Coverage is of the population truth unless marked sample; se = sqrt(0.95 · 0.05 / reps). Flag `*`: below 0.95 − 2 se; `c`: at or above 0.99. Stuck, trapped and converged are per rep, repeated on the three estimand rows.

## Per cell and estimand

| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | estimand | reps | cover pop ± se | cover sample | width | bias | RMSE | int. score | med R-hat | med ESS | stuck | trapped | trapped 6d | converged: n, cover | flag | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | gaussian | 2000 | 0.5 | 0.1 | hier | true | all | auto | 12000 | pate | 60 | 1.000 ± 0.028 | 1.000 | 0.7065 | +0.0402 | 0.1280 | 0.7065 | 1.051 | 85 | 0.08 | 0.00 | 0.00 | 21, 1.000 | c |  |
| 4 | gaussian | 2000 | 0.5 | 0.1 | hier | true | all | auto | 12000 | patt | 60 | 0.983 ± 0.028 | 0.983 | 0.6502 | -0.0907 | 0.1445 | 0.6740 | 1.037 | 99 | 0.08 | 0.00 | 0.00 | 21, 0.952 |  |  |
| 4 | gaussian | 2000 | 0.5 | 0.1 | hier | true | all | auto | 12000 | patu | 60 | 0.983 ± 0.028 | 0.983 | 1.0359 | +0.1234 | 0.2221 | 1.0669 | 1.050 | 85 | 0.08 | 0.00 | 0.00 | 21, 1.000 |  |  |
| 4 | gaussian | 2000 | 0.95 | 0.1 | hier | true | all | auto | 12000 | pate | 60 | 0.983 ± 0.028 | 0.983 | 0.1517 | +0.0183 | 0.0355 | 0.1613 | 1.024 | 138 | 0.03 | 0.00 | 0.00 | 41, 1.000 |  |  |
| 4 | gaussian | 2000 | 0.95 | 0.1 | hier | true | all | auto | 12000 | patt | 60 | 0.967 ± 0.028 | 0.983 | 0.1350 | -0.0215 | 0.0330 | 0.1392 | 1.019 | 176 | 0.03 | 0.00 | 0.00 | 41, 0.976 |  |  |
| 4 | gaussian | 2000 | 0.95 | 0.1 | hier | true | all | auto | 12000 | patu | 60 | 0.967 ± 0.028 | 0.967 | 0.2252 | +0.0430 | 0.0642 | 0.2672 | 1.023 | 140 | 0.03 | 0.00 | 0.00 | 41, 0.976 |  |  |
| 4 | weak_iv | 2000 | 0.5 | 0.2 | hier | true | all | auto | 12000 | pate | 60 | 0.983 ± 0.028 | 0.983 | 0.5880 | +0.0464 | 0.1408 | 0.5913 | 1.036 | 118 | 0.12 | 0.00 | 0.00 | 35, 1.000 |  |  |
| 4 | weak_iv | 2000 | 0.5 | 0.2 | hier | true | all | auto | 12000 | patt | 60 | 0.967 ± 0.028 | 0.950 | 0.5429 | -0.0649 | 0.1286 | 0.6631 | 1.023 | 157 | 0.12 | 0.00 | 0.00 | 35, 1.000 |  |  |
| 4 | weak_iv | 2000 | 0.5 | 0.2 | hier | true | all | auto | 12000 | patu | 60 | 0.983 ± 0.028 | 0.983 | 0.8755 | +0.1165 | 0.2238 | 0.8921 | 1.036 | 114 | 0.12 | 0.00 | 0.00 | 35, 1.000 |  |  |
| 4 | weak_iv | 2000 | 0.95 | 0.2 | hier | true | all | auto | 12000 | pate | 60 | 0.983 ± 0.028 | 0.983 | 0.1287 | +0.0136 | 0.0285 | 0.1515 | 1.018 | 207 | 0.00 | 0.00 | 0.00 | 51, 0.980 |  |  |
| 4 | weak_iv | 2000 | 0.95 | 0.2 | hier | true | all | auto | 12000 | patt | 60 | 0.967 ± 0.028 | 0.967 | 0.1193 | -0.0136 | 0.0282 | 0.1438 | 1.018 | 204 | 0.00 | 0.00 | 0.00 | 51, 0.961 |  |  |
| 4 | weak_iv | 2000 | 0.95 | 0.2 | hier | true | all | auto | 12000 | patu | 60 | 0.967 ± 0.028 | 0.967 | 0.1912 | +0.0308 | 0.0493 | 0.2426 | 1.016 | 214 | 0.00 | 0.00 | 0.00 | 51, 0.961 |  |  |

## Per cell: time and fit

Seconds per rep (one process, all chains and effects), separated share, clusters with ≥ 5% of units, and the posterior Σ scale r (data value).

| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | reps | s/rep mean | s/rep max | sep | k (≥ 5%) | r1, r0 post (data) | median F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | gaussian | 2000 | 0.5 | 0.1 | hier | true | all | auto | 12000 | 60 | 515 | 584 | 0.002 | 1.25 | 0.242, 0.156 (0.229, 0.113) | 6.0 |
| 4 | gaussian | 2000 | 0.95 | 0.1 | hier | true | all | auto | 12000 | 60 | 472 | 493 | 0.000 | 1.01 | 0.041, 0.021 (0.019, 0.010) | 7.3 |
| 4 | weak_iv | 2000 | 0.5 | 0.2 | hier | true | all | auto | 12000 | 60 | 533 | 630 | 0.003 | 1.38 | 0.238, 0.153 (0.226, 0.112) | 24.1 |
| 4 | weak_iv | 2000 | 0.95 | 0.2 | hier | true | all | auto | 12000 | 60 | 478 | 504 | 0.000 | 1.01 | 0.041, 0.021 (0.019, 0.010) | 23.5 |

## Seconds per rep per tier

| tier | cells | reps | mean | max |
|---|---|---|---|---|
| 4 | 4 | 240 | 499 | 630 |

## Tier 4: coverage by first-stage F tercile (descriptive)

Terciles of the reps' first-stage F within each group (cut at its 1/3 and 2/3 quantiles).

| group | tercile | reps | F range | cover PATE | cover PATT | cover PATU | stuck |
|---|---|---|---|---|---|---|---|
| gaussian r2=0.5 iv=0.1 | 1 | 20 | 0.2–3.7 | 1.000 | 1.000 | 1.000 | 0.10 |
| gaussian r2=0.5 iv=0.1 | 2 | 20 | 4.4–7.9 | 1.000 | 0.950 | 0.950 | 0.10 |
| gaussian r2=0.5 iv=0.1 | 3 | 20 | 8.0–19.6 | 1.000 | 1.000 | 1.000 | 0.05 |
| gaussian r2=0.95 iv=0.1 | 1 | 20 | 0.8–5.1 | 1.000 | 1.000 | 1.000 | 0.05 |
| gaussian r2=0.95 iv=0.1 | 2 | 20 | 5.4–9.2 | 1.000 | 0.950 | 0.950 | 0.05 |
| gaussian r2=0.95 iv=0.1 | 3 | 20 | 9.4–22.6 | 0.950 | 0.950 | 0.950 | 0.00 |
| weak_iv r2=0.5 iv=0.2 | 1 | 20 | 6.6–20.7 | 1.000 | 1.000 | 1.000 | 0.10 |
| weak_iv r2=0.5 iv=0.2 | 2 | 20 | 20.8–27.2 | 1.000 | 1.000 | 1.000 | 0.20 |
| weak_iv r2=0.5 iv=0.2 | 3 | 20 | 27.3–43.7 | 0.950 | 0.900 | 0.950 | 0.05 |
| weak_iv r2=0.95 iv=0.2 | 1 | 20 | 6.0–19.2 | 1.000 | 1.000 | 1.000 | 0.00 |
| weak_iv r2=0.95 iv=0.2 | 2 | 20 | 19.7–27.5 | 0.950 | 1.000 | 0.950 | 0.00 |
| weak_iv r2=0.95 iv=0.2 | 3 | 20 | 27.6–45.8 | 1.000 | 0.900 | 0.950 | 0.00 |
| all tier 4 cells | 1 | 80 | 0.2–7.9 | 1.000 | 0.975 | 0.975 | 0.09 |
| all tier 4 cells | 2 | 80 | 8.0–20.6 | 0.988 | 0.988 | 0.988 | 0.03 |
| all tier 4 cells | 3 | 80 | 20.7–45.8 | 0.975 | 0.950 | 0.963 | 0.06 |

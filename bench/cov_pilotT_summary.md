# Coverage summary: `bench/cov_pilotT.csv`

Rules: `docs/briefs/coverage_tiers_brief.md`; definitions in the header of `bench/coverage_summary.jl`. Coverage is of the population truth unless marked sample; se = sqrt(0.95 · 0.05 / reps). Flag `*`: below 0.95 − 2 se; `c`: at or above 0.99. Stuck, trapped and converged are per rep, repeated on the three estimand rows.

## Per cell and estimand

| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | estimand | reps | cover pop ± se | cover sample | width | bias | RMSE | int. score | med R-hat | med ESS | stuck | trapped | trapped 6d | converged: n, cover | flag | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | roy | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | pate | 2 | 1.000 ± 0.154 | 1.000 | 0.1700 | +0.0069 | 0.0071 | 0.1700 | 1.009 | 557 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 2 | roy | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | patt | 2 | 1.000 ± 0.154 | 1.000 | 0.1455 | +0.0215 | 0.0257 | 0.1455 | 1.004 | 1080 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 2 | roy | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.2770 | -0.0278 | 0.0278 | 0.2770 | 1.012 | 428 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 2 | roy | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | pate | 2 | 1.000 ± 0.154 | 1.000 | 0.0402 | +0.0086 | 0.0093 | 0.0402 | 1.004 | 842 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 2 | roy | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patt | 2 | 1.000 ± 0.154 | 1.000 | 0.0325 | -0.0024 | 0.0026 | 0.0325 | 1.002 | 1149 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 2 | roy | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.0649 | +0.0126 | 0.0150 | 0.0649 | 1.005 | 703 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 2 | skewed | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | pate | 2 | 1.000 ± 0.154 | 1.000 | 0.2091 | +0.0262 | 0.0306 | 0.2091 | 1.010 | 426 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 2 | skewed | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | patt | 2 | 1.000 ± 0.154 | 1.000 | 0.1718 | +0.0383 | 0.0421 | 0.1718 | 1.011 | 740 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 2 | skewed | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.3298 | +0.0210 | 0.0246 | 0.3298 | 1.017 | 339 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 2 | skewed | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | pate | 2 | 1.000 ± 0.154 | 1.000 | 0.0465 | +0.0048 | 0.0085 | 0.0465 | 1.032 | 293 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 2 | skewed | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patt | 2 | 1.000 ± 0.154 | 1.000 | 0.0373 | -0.0141 | 0.0142 | 0.0373 | 1.013 | 737 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 2 | skewed | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.0755 | +0.0156 | 0.0207 | 0.0755 | 1.054 | 238 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 3 | gaussian | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | pate | 2 | 0.500 ± 0.154 | 0.500 | 0.0930 | -0.0348 | 0.0379 | 0.1726 | 1.005 | 1186 | 0.00 | 0.00 | 0.00 | 2, 0.500 | *, marginal | **finding** (tier 3: below 0.85); undetermined (2 converged) |
| 3 | gaussian | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | patt | 2 | 0.500 ± 0.154 | 0.500 | 0.1071 | -0.0418 | 0.0481 | 0.3223 | 1.002 | 1716 | 0.00 | 0.00 | 0.00 | 2, 0.500 | *, marginal | **finding** (tier 3: below 0.85); undetermined (2 converged) |
| 3 | gaussian | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.1333 | -0.0282 | 0.0304 | 0.1333 | 1.007 | 993 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c | tier 3: not a finding |
| 3 | mixture | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | pate | 2 | 1.000 ± 0.154 | 1.000 | 0.1240 | -0.0504 | 0.0505 | 0.1240 | 1.026 | 372 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c | tier 3: not a finding |
| 3 | mixture | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | patt | 2 | 1.000 ± 0.154 | 1.000 | 0.1234 | -0.0365 | 0.0382 | 0.1234 | 1.014 | 712 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c | tier 3: not a finding |
| 3 | mixture | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.1884 | -0.0609 | 0.0622 | 0.1884 | 1.026 | 343 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c | tier 3: not a finding |
| 4 | gaussian | 2000 | 0.5 | 0.1 | hier | true | all | auto | 12000 | pate | 2 | 1.000 ± 0.154 | 1.000 | 0.6494 | -0.0662 | 0.0698 | 0.6494 | 1.056 | 120 | 0.00 | 0.00 | 0.00 | 0, — | c |  |
| 4 | gaussian | 2000 | 0.5 | 0.1 | hier | true | all | auto | 12000 | patt | 2 | 1.000 ± 0.154 | 1.000 | 0.7328 | +0.1305 | 0.1306 | 0.7328 | 1.027 | 99 | 0.00 | 0.00 | 0.00 | 0, — | c |  |
| 4 | gaussian | 2000 | 0.5 | 0.1 | hier | true | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.9307 | -0.1827 | 0.1884 | 0.9307 | 1.060 | 117 | 0.00 | 0.00 | 0.00 | 0, — | c |  |
| 4 | gaussian | 2000 | 0.95 | 0.1 | hier | true | all | auto | 12000 | pate | 2 | 1.000 ± 0.154 | 1.000 | 0.1320 | +0.0372 | 0.0376 | 0.1320 | 1.018 | 225 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 4 | gaussian | 2000 | 0.95 | 0.1 | hier | true | all | auto | 12000 | patt | 2 | 1.000 ± 0.154 | 1.000 | 0.1316 | -0.0133 | 0.0216 | 0.1316 | 1.036 | 155 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 4 | gaussian | 2000 | 0.95 | 0.1 | hier | true | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.2019 | +0.0672 | 0.0704 | 0.2019 | 1.015 | 229 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 4 | weak_iv | 2000 | 0.5 | 0.2 | hier | true | all | auto | 12000 | pate | 2 | 1.000 ± 0.154 | 1.000 | 0.5617 | +0.0319 | 0.1977 | 0.5617 | 1.044 | 87 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 4 | weak_iv | 2000 | 0.5 | 0.2 | hier | true | all | auto | 12000 | patt | 2 | 1.000 ± 0.154 | 1.000 | 0.5404 | -0.0065 | 0.0245 | 0.5404 | 1.024 | 198 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 4 | weak_iv | 2000 | 0.5 | 0.2 | hier | true | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.8001 | +0.0594 | 0.3365 | 0.8001 | 1.045 | 89 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 4 | weak_iv | 2000 | 0.95 | 0.2 | hier | true | all | auto | 12000 | pate | 2 | 1.000 ± 0.154 | 1.000 | 0.1191 | -0.0170 | 0.0170 | 0.1191 | 1.019 | 255 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 4 | weak_iv | 2000 | 0.95 | 0.2 | hier | true | all | auto | 12000 | patt | 2 | 1.000 ± 0.154 | 1.000 | 0.1194 | -0.0072 | 0.0083 | 0.1194 | 1.021 | 244 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 4 | weak_iv | 2000 | 0.95 | 0.2 | hier | true | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.1765 | -0.0219 | 0.0220 | 0.1765 | 1.020 | 232 | 0.00 | 0.00 | 0.00 | 2, 1.000 | c |  |
| 1b | mixture | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | pate | 2 | 1.000 ± 0.154 | 1.000 | 0.2022 | +0.0021 | 0.0252 | 0.2022 | 1.012 | 334 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 1b | mixture | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patt | 2 | 1.000 ± 0.154 | 1.000 | 0.3486 | +0.0372 | 0.0382 | 0.3486 | 1.004 | 814 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |
| 1b | mixture | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | patu | 2 | 1.000 ± 0.154 | 1.000 | 0.2052 | -0.0217 | 0.0430 | 0.2052 | 1.053 | 77 | 0.00 | 0.00 | 0.00 | 1, 1.000 | c |  |

## Per cell: time and fit

Seconds per rep (one process, all chains and effects), separated share, clusters with ≥ 5% of units, and the posterior Σ scale r (data value).

| tier | scenario | n | r2 | iv | prior | diag | move | hold | M | reps | s/rep mean | s/rep max | sep | k (≥ 5%) | r1, r0 post (data) | median F |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | roy | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | 2 | 445 | 450 | 0.000 | 1.09 | 0.208, 0.128 (0.210, 0.101) | 261.4 |
| 2 | roy | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | 2 | 414 | 416 | 0.000 | 1.00 | 0.034, 0.014 (0.017, 0.010) | 265.1 |
| 2 | skewed | 2000 | 0.5 | 1.0 | hier | true | all | auto | 12000 | 2 | 559 | 573 | 0.001 | 3.02 | 0.185, 0.102 (0.249, 0.111) | 298.4 |
| 2 | skewed | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | 2 | 472 | 474 | 0.000 | 2.11 | 0.028, 0.012 (0.020, 0.010) | 311.7 |
| 3 | gaussian | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | 2 | 468 | 474 | 0.000 | 1.07 | 0.186, 0.198 (0.145, 0.143) | 266.4 |
| 3 | mixture | 2000 | 0.7 | 1.0 | hier | false | all | auto | 12000 | 2 | 550 | 580 | 0.002 | 2.03 | 0.158, 0.182 (0.138, 0.150) | 226.6 |
| 4 | gaussian | 2000 | 0.5 | 0.1 | hier | true | all | auto | 12000 | 2 | 408 | 416 | 0.001 | 1.16 | 0.239, 0.155 (0.243, 0.120) | 4.2 |
| 4 | gaussian | 2000 | 0.95 | 0.1 | hier | true | all | auto | 12000 | 2 | 375 | 378 | 0.000 | 1.00 | 0.042, 0.020 (0.019, 0.010) | 10.4 |
| 4 | weak_iv | 2000 | 0.5 | 0.2 | hier | true | all | auto | 12000 | 2 | 482 | 491 | 0.001 | 1.22 | 0.235, 0.158 (0.225, 0.110) | 22.5 |
| 4 | weak_iv | 2000 | 0.95 | 0.2 | hier | true | all | auto | 12000 | 2 | 453 | 460 | 0.000 | 1.02 | 0.038, 0.022 (0.018, 0.010) | 15.2 |
| 1b | mixture | 2000 | 0.95 | 1.0 | hier | true | all | auto | 12000 | 2 | 433 | 434 | 0.002 | 3.01 | 0.013, 0.001 (0.010, 0.500) | 219.4 |

## Seconds per rep per tier

| tier | cells | reps | mean | max |
|---|---|---|---|---|
| 1b | 1 | 2 | 433 | 434 |
| 2 | 4 | 8 | 472 | 573 |
| 3 | 2 | 4 | 509 | 580 |
| 4 | 4 | 8 | 430 | 491 |

## Tier 4: coverage by first-stage F tercile (descriptive)

Terciles of the reps' first-stage F within each group (cut at its 1/3 and 2/3 quantiles).

| group | tercile | reps | F range | cover PATE | cover PATT | cover PATU | stuck |
|---|---|---|---|---|---|---|---|
| gaussian r2=0.5 iv=0.1 | 1 | 1 | 2.1–2.1 | 1.000 | 1.000 | 1.000 | 0.00 |
| gaussian r2=0.5 iv=0.1 | 3 | 1 | 6.2–6.2 | 1.000 | 1.000 | 1.000 | 0.00 |
| gaussian r2=0.95 iv=0.1 | 1 | 1 | 1.7–1.7 | 1.000 | 1.000 | 1.000 | 0.00 |
| gaussian r2=0.95 iv=0.1 | 3 | 1 | 19.2–19.2 | 1.000 | 1.000 | 1.000 | 0.00 |
| weak_iv r2=0.5 iv=0.2 | 1 | 1 | 19.9–19.9 | 1.000 | 1.000 | 1.000 | 0.00 |
| weak_iv r2=0.5 iv=0.2 | 3 | 1 | 25.2–25.2 | 1.000 | 1.000 | 1.000 | 0.00 |
| weak_iv r2=0.95 iv=0.2 | 1 | 1 | 8.2–8.2 | 1.000 | 1.000 | 1.000 | 0.00 |
| weak_iv r2=0.95 iv=0.2 | 3 | 1 | 22.1–22.1 | 1.000 | 1.000 | 1.000 | 0.00 |
| all tier 4 cells | 1 | 3 | 1.7–6.2 | 1.000 | 1.000 | 1.000 | 0.00 |
| all tier 4 cells | 2 | 2 | 8.2–19.2 | 1.000 | 1.000 | 1.000 | 0.00 |
| all tier 4 cells | 3 | 3 | 19.9–25.2 | 1.000 | 1.000 | 1.000 | 0.00 |

## Tier 1b: mixture, n = 2000, r2 = 0.95 under the current defaults

Tier 1 rows: `bench/coverage_tier1_n2000*.csv`, prior hier (move none, hold 0, M = 6000). Descriptive only: the arms differ in move, hold and M at once.

Cell: move = all, hold = auto, M = 12000; 2 reps.

| measure | this arm | Wilson 95% | tier 1 (paired reps) |
|---|---|---|---|
| stuck | 0/2 = 0.00 | 0.00–0.66 | 1/2 |
| trapped | 0/2 = 0.00 | 0.00–0.66 | NA (no per-chain columns) |
| trapped 6d | 0/2 = 0.00 | 0.00–0.66 | NA (no per-chain columns) |
| cover pate | 2/2 = 1.000 | 0.342–1.000 | 2/2 = 1.000 |
| cover patt | 2/2 = 1.000 | 0.342–1.000 | 2/2 = 1.000 |
| cover patu | 2/2 = 1.000 | 0.342–1.000 | 2/2 = 1.000 |

Paired with tier 1: 2 of 2 reps; seeds and sample truths equal tier 1's: yes.

McNemar, population coverage, per estimand (b = tier 1 covers and this arm does not, c = the reverse; exact two-sided p):

| estimand | both | tier 1 only (b) | this arm only (c) | neither | p |
|---|---|---|---|---|---|
| pate | 2 | 0 | 0 | 0 | 1.000 |
| patt | 2 | 0 | 0 | 0 | 1.000 |
| patu | 2 | 0 | 0 | 0 | 1.000 |


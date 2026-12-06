# Phase 7 confirmation run: the burn-in hold (F6) and a 2× M arm

Brief: `docs/briefs/phase7_f6_brief.md` (its adopted plan critique supersedes the earlier rules). Arms: D = the current default (6d's arm-D rows), F = D + `burnin_hold = 500`, L = D with 2× M and 2× thin (mixture n = 2000 only). Population-truth coverage (MC se). Stuck: PATE or PATU R-hat > 1.1. Inputs: `bench/phase7_confirm*.csv`.

## Completeness

All expected rows are present (3000 rows; no duplicates).

## Check: L's sweeps 1–6000 are D's chain

- |L-window chain mean − D chain mean| / L-window chain sd over 1200 chain-estimands: max 0.073, 99th percentile 0.046, 0 above 0.25.
- Separated share, |L window − D|: max 0.0050. R-hat, L window − D: median -0.0007, range -0.010 to +0.008.
- D's trapped reps with D's own chain means instead of the L-window means (information; the rules below are computed both ways): the same in every rep.

**Check (every chain mean within 0.25 sd): pass**

## Per cell, estimand and arm

Paired reps only (gaussian cells: reps 1–50 of D). D's trapped reps use the L-window means. ESS per 1000 post-burn-in sweeps (4 chains; D and F 4 × 4500 sweeps, L 4 × 9000). Time per task is reported but not compared: 6d ran its arms concurrently.

| Cell | Estimand | Arm | Reps | Coverage | Bias | RMSE | Width | Stuck | Trapped reps | Sep. median (q90) | ESS/1000 sweeps median | s/task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixture 500 r2=0.5 | PATE | D | 100 | 0.95 (0.02) | -0.096 | 0.169 | 0.619 | 0.02 | n/a | 0.006 (0.044) | 10.8 | 76 |
| mixture 500 r2=0.5 | PATE | F | 100 | 0.95 (0.02) | -0.098 | 0.168 | 0.609 | 0.00 | 0 | 0.007 (0.040) | 10.4 | 93 |
| mixture 500 r2=0.5 | PATT | D | 100 | 0.84 (0.04) | -0.211 | 0.303 | 0.792 | 0.02 | n/a | 0.006 (0.044) | 21.8 | 76 |
| mixture 500 r2=0.5 | PATT | F | 100 | 0.85 (0.04) | -0.214 | 0.298 | 0.776 | 0.00 | 0 | 0.007 (0.040) | 21.4 | 93 |
| mixture 500 r2=0.5 | PATU | D | 100 | 0.99 (0.01) | -0.012 | 0.136 | 0.814 | 0.02 | n/a | 0.006 (0.044) | 8.4 | 76 |
| mixture 500 r2=0.5 | PATU | F | 100 | 1.00 (0.00) | -0.014 | 0.138 | 0.805 | 0.00 | 0 | 0.007 (0.040) | 8.8 | 93 |
| mixture 500 r2=0.95 | PATE | D | 150 | 0.90 (0.02) | -0.068 | 0.143 | 0.532 | 0.22 | n/a | 0.011 (0.066) | 13.2 | 78 |
| mixture 500 r2=0.95 | PATE | F | 150 | 0.88 (0.03) | -0.077 | 0.135 | 0.412 | 0.01 | 0 | 0.006 (0.040) | 17.5 | 83 |
| mixture 500 r2=0.95 | PATT | D | 150 | 0.86 (0.03) | -0.171 | 0.281 | 0.840 | 0.22 | n/a | 0.011 (0.066) | 15.9 | 78 |
| mixture 500 r2=0.95 | PATT | F | 150 | 0.83 (0.03) | -0.176 | 0.279 | 0.767 | 0.01 | 0 | 0.006 (0.040) | 19.4 | 83 |
| mixture 500 r2=0.95 | PATU | D | 150 | 0.99 (0.01) | +0.013 | 0.101 | 0.490 | 0.22 | n/a | 0.011 (0.066) | 8.2 | 78 |
| mixture 500 r2=0.95 | PATU | F | 150 | 0.99 (0.01) | +0.001 | 0.060 | 0.303 | 0.01 | 0 | 0.006 (0.040) | 12.5 | 83 |
| mixture 2000 r2=0.95 | PATE | D | 60 | 0.98 (0.02) | -0.014 | 0.092 | 0.405 | 0.43 | 13 | 0.002 (0.062) | 6.3 | 312 |
| mixture 2000 r2=0.95 | PATE | F | 60 | 1.00 (0.00) | -0.019 | 0.049 | 0.213 | 0.28 | 0 | 0.001 (0.011) | 8.8 | 317 |
| mixture 2000 r2=0.95 | PATE | L | 60 | 1.00 (0.00) | -0.014 | 0.077 | 0.343 | 0.23 | 10 | 0.001 (0.049) | 6.9 | 544 |
| mixture 2000 r2=0.95 | PATT | D | 60 | 0.97 (0.02) | -0.038 | 0.150 | 0.580 | 0.43 | 13 | 0.002 (0.062) | 17.2 | 312 |
| mixture 2000 r2=0.95 | PATT | F | 60 | 0.95 (0.03) | -0.048 | 0.100 | 0.378 | 0.28 | 0 | 0.001 (0.011) | 22.5 | 317 |
| mixture 2000 r2=0.95 | PATT | L | 60 | 0.95 (0.03) | -0.035 | 0.155 | 0.510 | 0.23 | 10 | 0.001 (0.049) | 18.6 | 544 |
| mixture 2000 r2=0.95 | PATU | D | 60 | 1.00 (0.00) | +0.005 | 0.105 | 0.392 | 0.43 | 13 | 0.002 (0.062) | 2.4 | 312 |
| mixture 2000 r2=0.95 | PATU | F | 60 | 1.00 (0.00) | +0.004 | 0.033 | 0.193 | 0.28 | 0 | 0.001 (0.011) | 3.2 | 317 |
| mixture 2000 r2=0.95 | PATU | L | 60 | 1.00 (0.00) | +0.002 | 0.068 | 0.343 | 0.23 | 10 | 0.001 (0.049) | 2.6 | 544 |
| mixture 2000 r2=0.5 | PATE | D | 40 | 0.97 (0.02) | -0.044 | 0.102 | 0.412 | 0.28 | 1 | 0.002 (0.009) | 4.3 | 314 |
| mixture 2000 r2=0.5 | PATE | F | 40 | 0.97 (0.02) | -0.044 | 0.100 | 0.403 | 0.28 | 0 | 0.001 (0.007) | 4.5 | 337 |
| mixture 2000 r2=0.5 | PATE | L | 40 | 0.97 (0.02) | -0.043 | 0.103 | 0.418 | 0.07 | 1 | 0.002 (0.012) | 3.8 | 643 |
| mixture 2000 r2=0.5 | PATT | D | 40 | 0.82 (0.06) | -0.054 | 0.147 | 0.405 | 0.28 | 1 | 0.002 (0.009) | 25.1 | 314 |
| mixture 2000 r2=0.5 | PATT | F | 40 | 0.78 (0.07) | -0.060 | 0.137 | 0.375 | 0.28 | 0 | 0.001 (0.007) | 24.0 | 337 |
| mixture 2000 r2=0.5 | PATT | L | 40 | 0.80 (0.06) | -0.053 | 0.147 | 0.407 | 0.07 | 1 | 0.002 (0.012) | 22.6 | 643 |
| mixture 2000 r2=0.5 | PATU | D | 40 | 1.00 (0.00) | -0.037 | 0.115 | 0.615 | 0.28 | 1 | 0.002 (0.009) | 3.6 | 314 |
| mixture 2000 r2=0.5 | PATU | F | 40 | 1.00 (0.00) | -0.031 | 0.118 | 0.619 | 0.28 | 0 | 0.001 (0.007) | 3.9 | 337 |
| mixture 2000 r2=0.5 | PATU | L | 40 | 1.00 (0.00) | -0.036 | 0.119 | 0.624 | 0.07 | 1 | 0.002 (0.012) | 3.1 | 643 |
| gaussian 500 r2=0.5 | PATE | D | 50 | 0.94 (0.03) | +0.014 | 0.097 | 0.430 | 0.00 | n/a | 0.003 (0.005) | 14.7 | 77 |
| gaussian 500 r2=0.5 | PATE | F | 50 | 0.96 (0.03) | +0.013 | 0.097 | 0.426 | 0.00 | 0 | 0.003 (0.005) | 14.9 | 92 |
| gaussian 500 r2=0.5 | PATT | D | 50 | 0.94 (0.03) | -0.019 | 0.094 | 0.354 | 0.00 | n/a | 0.003 (0.005) | 34.8 | 77 |
| gaussian 500 r2=0.5 | PATT | F | 50 | 0.94 (0.03) | -0.019 | 0.094 | 0.353 | 0.00 | 0 | 0.003 (0.005) | 37.4 | 92 |
| gaussian 500 r2=0.5 | PATU | D | 50 | 0.96 (0.03) | +0.042 | 0.164 | 0.678 | 0.00 | n/a | 0.003 (0.005) | 13.0 | 77 |
| gaussian 500 r2=0.5 | PATU | F | 50 | 0.96 (0.03) | +0.040 | 0.164 | 0.671 | 0.00 | 0 | 0.003 (0.005) | 12.8 | 92 |
| gaussian 500 r2=0.95 | PATE | D | 50 | 0.90 (0.04) | -0.002 | 0.023 | 0.089 | 0.00 | n/a | 0.000 (0.001) | 34.1 | 77 |
| gaussian 500 r2=0.95 | PATE | F | 50 | 0.92 (0.04) | -0.002 | 0.023 | 0.089 | 0.00 | 0 | 0.000 (0.001) | 34.5 | 60 |
| gaussian 500 r2=0.95 | PATT | D | 50 | 0.90 (0.04) | -0.007 | 0.024 | 0.079 | 0.00 | n/a | 0.000 (0.001) | 53.2 | 77 |
| gaussian 500 r2=0.95 | PATT | F | 50 | 0.90 (0.04) | -0.006 | 0.024 | 0.080 | 0.00 | 0 | 0.000 (0.001) | 54.7 | 60 |
| gaussian 500 r2=0.95 | PATU | D | 50 | 0.90 (0.04) | +0.003 | 0.035 | 0.137 | 0.00 | n/a | 0.000 (0.001) | 30.0 | 77 |
| gaussian 500 r2=0.95 | PATU | F | 50 | 0.90 (0.04) | +0.003 | 0.035 | 0.136 | 0.00 | 0 | 0.000 (0.001) | 29.4 | 60 |

## Rule 1 (primary): reps with a trapped chain, D vs F, mixture n = 2000 pooled

Power (brief, adopted): D6 saw 8 → 0 estimate-distorting traps, so rule 1 is well powered. The stuck-rate test had power of only 0.4–0.8, so it is reported, not ruled on.

### D's traps from the L-window means

| Cell | Reps | Trapped D | Trapped F | Stuck D | Stuck F |
|---|---|---|---|---|---|
| mixture 2000 r2=0.95 | 60 | 13 | 0 | 26 | 17 |
| mixture 2000 r2=0.5 | 40 | 1 | 0 | 11 | 11 |

- Trapped reps: D 14, F 0 of 100; McNemar b (D only) = 14, c (F only) = 0, one-sided p = 0.0001.
- Guard, pooled stuck rate: D 0.370, F 0.280: pass.
- Stuck rate (reported, not ruled on): McNemar b = 18, c = 9, one-sided p = 0.0610.
- With these D traps: PASS.

### D's traps from the 6d chain means

| Cell | Reps | Trapped D | Trapped F | Stuck D | Stuck F |
|---|---|---|---|---|---|
| mixture 2000 r2=0.95 | 60 | 13 | 0 | 26 | 17 |
| mixture 2000 r2=0.5 | 40 | 1 | 0 | 11 | 11 |

- Trapped reps: D 14, F 0 of 100; McNemar b (D only) = 14, c (F only) = 0, one-sided p = 0.0001.
- Guard, pooled stuck rate: D 0.370, F 0.280: pass.
- Stuck rate (reported, not ruled on): McNemar b = 18, c = 9, one-sided p = 0.0610.
- With these D traps: PASS.

**Rule 1: PASS**

## Rule 2: 6d's harm rule, F vs D

| Cell | Estimand | Coverage loss | McNemar b / c, p | RMSE ratio (5% lower bound) | Flag |
|---|---|---|---|---|---|
| mixture 500 r2=0.5 | PATE | +0.00 | 1 / 1, 0.750 | 0.993 (0.978) |  |
| mixture 500 r2=0.5 | PATT | -0.01 | 1 / 2, 0.875 | 0.986 (0.973) |  |
| mixture 500 r2=0.5 | PATU | -0.01 | 0 / 1, 1.000 | 1.017 (0.989) |  |
| mixture 500 r2=0.95 | PATE | +0.02 | 4 / 1, 0.188 | 0.948 (0.881) |  |
| mixture 500 r2=0.95 | PATT | +0.03 | 5 / 0, 0.031 | 0.992 (0.959) |  |
| mixture 500 r2=0.95 | PATU | +0.00 | 1 / 1, 0.750 | 0.594 (0.480) |  |
| mixture 2000 r2=0.95 | PATE | -0.02 | 0 / 1, 1.000 | 0.539 (0.428) |  |
| mixture 2000 r2=0.95 | PATT | +0.02 | 1 / 0, 0.500 | 0.665 (0.498) |  |
| mixture 2000 r2=0.95 | PATU | +0.00 | 0 / 0, 1.000 | 0.317 (0.233) |  |
| mixture 2000 r2=0.5 | PATE | +0.00 | 0 / 0, 1.000 | 0.979 (0.914) |  |
| mixture 2000 r2=0.5 | PATT | +0.05 | 2 / 0, 0.250 | 0.926 (0.813) |  |
| mixture 2000 r2=0.5 | PATU | +0.00 | 0 / 0, 1.000 | 1.023 (0.941) |  |
| gaussian 500 r2=0.5 | PATE | -0.02 | 0 / 1, 1.000 | 0.997 (0.968) |  |
| gaussian 500 r2=0.5 | PATT | +0.00 | 0 / 0, 1.000 | 0.995 (0.977) |  |
| gaussian 500 r2=0.5 | PATU | +0.00 | 0 / 0, 1.000 | 0.998 (0.973) |  |
| gaussian 500 r2=0.95 | PATE | -0.02 | 0 / 1, 1.000 | 1.005 (0.988) |  |
| gaussian 500 r2=0.95 | PATT | +0.00 | 0 / 0, 1.000 | 1.003 (0.994) |  |
| gaussian 500 r2=0.95 | PATU | +0.00 | 0 / 0, 1.000 | 1.003 (0.990) |  |

Harm flags: 0; on the n = 2000 cells: false.

**Rule 2: PASS**

## Arm L (2× M): the split–merge rule

### D's traps from the L-window means

- D's stuck reps without a trapped chain (S): 23. Stuck under L: 3 (0.13; the bar is ≤ 0.50).
- D's trapped reps: 14. Stuck under L: 13; trapped under L: 11. (L cannot clear persistent traps by design.)

### D's traps from the 6d chain means

- D's stuck reps without a trapped chain (S): 23. Stuck under L: 3 (0.13; the bar is ≤ 0.50).
- D's trapped reps: 14. Stuck under L: 13; trapped under L: 11. (L cannot clear persistent traps by design.)

All n = 2000 reps: stuck D 0.370, L 0.170, F 0.280.

Stage 1's classes (`bench/phase7_diag_lib.jl`, from 6d's arm D):

| Class | Reps | Stuck D | Stuck L | Stuck F | median max R-hat D | L | F |
|---|---|---|---|---|---|---|---|
| slow | 23 | 23 | 3 | 17 | 1.149 | 1.052 | 1.135 |
| trapped | 14 | 14 | 13 | 2 | 1.609 | 1.459 | 1.048 |

**Split–merge rule: run-longer guidance suffices (L halves the stuck rate on S); do not spec split–merge now**

## Trapped reps per cell (secondary; D from the L-window means)

| Cell | Reps | D | F | L |
|---|---|---|---|---|
| mixture 500 r2=0.5 | 100 | n/a | 0 | n/a |
| mixture 500 r2=0.95 | 150 | n/a | 0 | n/a |
| mixture 2000 r2=0.95 | 60 | 13 | 0 | 10 |
| mixture 2000 r2=0.5 | 40 | 1 | 0 | 1 |
| gaussian 500 r2=0.5 | 50 | n/a | 0 | n/a |
| gaussian 500 r2=0.95 | 50 | n/a | 0 | n/a |

## Outcome

- Rule 1 (trapped reps fall, D → F; guard on the stuck rate): PASS.
- Rule 2 (harm, F vs D): PASS.
- **Make `burnin_hold = 500` the marginal default (slopes = :common, hierarchical = true): yes** (the user decides after a critique of the write-up).
- Split–merge (arm L): run-longer guidance suffices.

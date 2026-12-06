*Smoke run (2026-12-06): phase=smoke M=600 draws=200 hold=100, rep 1 of every cell; D rows from this run (dsource=self). Checks the harness and summary end to end only: the verdicts below mean nothing at 1 rep.*

# Phase 7 confirmation run: the burn-in hold (F6) and a 2× M arm

Brief: `docs/briefs/phase7_f6_brief.md` (its adopted plan critique supersedes the earlier rules). Arms: D = the current default (this run's D rows), F = D + `burnin_hold = 100`, L = D with 2× M and 2× thin (mixture n = 2000 only). Population-truth coverage (MC se). Stuck: PATE or PATU R-hat > 1.1. Inputs: `bench/phase7_confirm_smoke*.csv`; **rep 1 only (smoke)**.

## Completeness

All expected rows are present (42 rows; no duplicates).

## Check: L's sweeps 1–6000 are D's chain

- |L-window chain mean − D chain mean| / L-window chain sd over 24 chain-estimands: max 0.098, 99th percentile 0.093, 0 above 0.25.
- Separated share, |L window − D|: max 0.0018. R-hat, L window − D: median -0.0113, range -0.038 to +0.016.
- D's trapped reps with D's own chain means instead of the L-window means (information; the rules below are computed both ways): the same in every rep.

**Check (every chain mean within 0.25 sd): pass**

## Per cell, estimand and arm

Paired reps only (gaussian cells: reps 1–50 of D). D's trapped reps use the L-window means. ESS per 1000 post-burn-in sweeps (4 chains; D and F 4 × 4500 sweeps, L 4 × 9000). Time per task is reported but not compared: 6d ran its arms concurrently.

| Cell | Estimand | Arm | Reps | Coverage | Bias | RMSE | Width | Stuck | Trapped reps | Sep. median (q90) | ESS/1000 sweeps median | s/task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixture 500 r2=0.5 | PATE | D | 1 | 1.00 (0.00) | -0.114 | 0.114 | 0.516 | 1.00 | n/a | 0.003 (0.003) | 9.9 | 9 |
| mixture 500 r2=0.5 | PATE | F | 1 | 1.00 (0.00) | -0.060 | 0.060 | 0.542 | 1.00 | 0 | 0.002 (0.002) | 9.7 | 8 |
| mixture 500 r2=0.5 | PATT | D | 1 | 1.00 (0.00) | -0.210 | 0.210 | 0.675 | 1.00 | n/a | 0.003 (0.003) | 23.8 | 9 |
| mixture 500 r2=0.5 | PATT | F | 1 | 1.00 (0.00) | -0.177 | 0.177 | 0.573 | 1.00 | 0 | 0.002 (0.002) | 60.5 | 8 |
| mixture 500 r2=0.5 | PATU | D | 1 | 1.00 (0.00) | -0.034 | 0.034 | 0.712 | 1.00 | n/a | 0.003 (0.003) | 7.9 | 9 |
| mixture 500 r2=0.5 | PATU | F | 1 | 1.00 (0.00) | +0.036 | 0.036 | 0.765 | 1.00 | 0 | 0.002 (0.002) | 5.8 | 8 |
| mixture 500 r2=0.95 | PATE | D | 1 | 1.00 (0.00) | +0.063 | 0.063 | 0.936 | 1.00 | n/a | 0.201 (0.201) | 3.3 | 8 |
| mixture 500 r2=0.95 | PATE | F | 1 | 1.00 (0.00) | -0.137 | 0.137 | 0.364 | 1.00 | 0 | 0.004 (0.004) | 30.3 | 8 |
| mixture 500 r2=0.95 | PATT | D | 1 | 1.00 (0.00) | -0.181 | 0.181 | 0.718 | 1.00 | n/a | 0.201 (0.201) | 4.6 | 8 |
| mixture 500 r2=0.95 | PATT | F | 1 | 1.00 (0.00) | -0.252 | 0.252 | 0.718 | 1.00 | 0 | 0.004 (0.004) | 41.8 | 8 |
| mixture 500 r2=0.95 | PATU | D | 1 | 1.00 (0.00) | +0.250 | 0.250 | 1.220 | 1.00 | n/a | 0.201 (0.201) | 3.1 | 8 |
| mixture 500 r2=0.95 | PATU | F | 1 | 1.00 (0.00) | -0.055 | 0.055 | 0.242 | 1.00 | 0 | 0.004 (0.004) | 13.9 | 8 |
| mixture 2000 r2=0.95 | PATE | D | 1 | 1.00 (0.00) | -0.020 | 0.020 | 0.347 | 1.00 | 1 | 0.084 (0.084) | 3.7 | 21 |
| mixture 2000 r2=0.95 | PATE | F | 1 | 1.00 (0.00) | +0.029 | 0.029 | 0.218 | 1.00 | 0 | 0.004 (0.004) | 10.6 | 22 |
| mixture 2000 r2=0.95 | PATE | L | 1 | 1.00 (0.00) | +0.012 | 0.012 | 0.312 | 1.00 | 1 | 0.030 (0.030) | 2.4 | 35 |
| mixture 2000 r2=0.95 | PATT | D | 1 | 1.00 (0.00) | +0.110 | 0.110 | 0.863 | 1.00 | 1 | 0.084 (0.084) | 3.9 | 21 |
| mixture 2000 r2=0.95 | PATT | F | 1 | 1.00 (0.00) | +0.011 | 0.011 | 0.346 | 1.00 | 0 | 0.004 (0.004) | 36.2 | 22 |
| mixture 2000 r2=0.95 | PATT | L | 1 | 1.00 (0.00) | +0.055 | 0.055 | 0.454 | 1.00 | 1 | 0.030 (0.030) | 4.0 | 35 |
| mixture 2000 r2=0.95 | PATU | D | 1 | 1.00 (0.00) | -0.112 | 0.112 | 0.640 | 1.00 | 1 | 0.084 (0.084) | 2.9 | 21 |
| mixture 2000 r2=0.95 | PATU | F | 1 | 1.00 (0.00) | +0.032 | 0.032 | 0.215 | 1.00 | 0 | 0.004 (0.004) | 3.9 | 22 |
| mixture 2000 r2=0.95 | PATU | L | 1 | 1.00 (0.00) | -0.025 | 0.025 | 0.541 | 1.00 | 1 | 0.030 (0.030) | 1.9 | 35 |
| mixture 2000 r2=0.5 | PATE | D | 1 | 1.00 (0.00) | -0.051 | 0.051 | 0.480 | 1.00 | 0 | 0.028 (0.028) | 4.7 | 24 |
| mixture 2000 r2=0.5 | PATE | F | 1 | 1.00 (0.00) | -0.084 | 0.084 | 0.365 | 1.00 | 0 | 0.001 (0.001) | 5.8 | 24 |
| mixture 2000 r2=0.5 | PATE | L | 1 | 1.00 (0.00) | -0.034 | 0.034 | 0.441 | 1.00 | 0 | 0.007 (0.007) | 3.9 | 38 |
| mixture 2000 r2=0.5 | PATT | D | 1 | 1.00 (0.00) | -0.190 | 0.190 | 0.432 | 1.00 | 0 | 0.028 (0.028) | 17.2 | 24 |
| mixture 2000 r2=0.5 | PATT | F | 1 | 0.00 (0.00) | -0.219 | 0.219 | 0.374 | 1.00 | 0 | 0.001 (0.001) | 11.8 | 24 |
| mixture 2000 r2=0.5 | PATT | L | 1 | 1.00 (0.00) | -0.167 | 0.167 | 0.390 | 1.00 | 0 | 0.007 (0.007) | 38.5 | 38 |
| mixture 2000 r2=0.5 | PATU | D | 1 | 1.00 (0.00) | +0.027 | 0.027 | 0.931 | 1.00 | 0 | 0.028 (0.028) | 3.2 | 24 |
| mixture 2000 r2=0.5 | PATU | F | 1 | 1.00 (0.00) | -0.011 | 0.011 | 0.549 | 1.00 | 0 | 0.001 (0.001) | 6.2 | 24 |
| mixture 2000 r2=0.5 | PATU | L | 1 | 1.00 (0.00) | +0.040 | 0.040 | 0.592 | 1.00 | 0 | 0.007 (0.007) | 2.8 | 38 |
| gaussian 500 r2=0.5 | PATE | D | 1 | 1.00 (0.00) | -0.056 | 0.056 | 0.306 | 1.00 | n/a | 0.004 (0.004) | 16.1 | 7 |
| gaussian 500 r2=0.5 | PATE | F | 1 | 1.00 (0.00) | -0.052 | 0.052 | 0.306 | 0.00 | 0 | 0.002 (0.002) | 24.2 | 8 |
| gaussian 500 r2=0.5 | PATT | D | 1 | 1.00 (0.00) | +0.065 | 0.065 | 0.287 | 1.00 | n/a | 0.004 (0.004) | 54.6 | 7 |
| gaussian 500 r2=0.5 | PATT | F | 1 | 1.00 (0.00) | +0.090 | 0.090 | 0.296 | 0.00 | 0 | 0.002 (0.002) | 53.9 | 8 |
| gaussian 500 r2=0.5 | PATU | D | 1 | 1.00 (0.00) | -0.165 | 0.165 | 0.468 | 1.00 | n/a | 0.004 (0.004) | 10.9 | 7 |
| gaussian 500 r2=0.5 | PATU | F | 1 | 1.00 (0.00) | -0.174 | 0.174 | 0.406 | 0.00 | 0 | 0.002 (0.002) | 19.7 | 8 |
| gaussian 500 r2=0.95 | PATE | D | 1 | 1.00 (0.00) | -0.011 | 0.011 | 0.088 | 0.00 | n/a | 0.001 (0.001) | 41.9 | 7 |
| gaussian 500 r2=0.95 | PATE | F | 1 | 1.00 (0.00) | -0.012 | 0.012 | 0.107 | 1.00 | 0 | 0.000 (0.000) | 10.1 | 7 |
| gaussian 500 r2=0.95 | PATT | D | 1 | 0.00 (0.00) | +0.051 | 0.051 | 0.081 | 0.00 | n/a | 0.001 (0.001) | 12.2 | 7 |
| gaussian 500 r2=0.95 | PATT | F | 1 | 0.00 (0.00) | +0.053 | 0.053 | 0.075 | 1.00 | 0 | 0.000 (0.000) | 41.6 | 7 |
| gaussian 500 r2=0.95 | PATU | D | 1 | 1.00 (0.00) | -0.036 | 0.036 | 0.130 | 0.00 | n/a | 0.001 (0.001) | 22.7 | 7 |
| gaussian 500 r2=0.95 | PATU | F | 1 | 1.00 (0.00) | -0.038 | 0.038 | 0.161 | 1.00 | 0 | 0.000 (0.000) | 8.6 | 7 |

## Rule 1 (primary): reps with a trapped chain, D vs F, mixture n = 2000 pooled

Power (brief, adopted): D6 saw 8 → 0 estimate-distorting traps, so rule 1 is well powered. The stuck-rate test had power of only 0.4–0.8, so it is reported, not ruled on.

### D's traps from the L-window means

| Cell | Reps | Trapped D | Trapped F | Stuck D | Stuck F |
|---|---|---|---|---|---|
| mixture 2000 r2=0.95 | 1 | 1 | 0 | 1 | 1 |
| mixture 2000 r2=0.5 | 1 | 0 | 0 | 1 | 1 |

- Trapped reps: D 1, F 0 of 2; McNemar b (D only) = 1, c (F only) = 0, one-sided p = 0.5000.
- Guard, pooled stuck rate: D 1.000, F 1.000: pass.
- Stuck rate (reported, not ruled on): McNemar b = 0, c = 0, one-sided p = 1.0000.
- With these D traps: FAIL.

### D's traps from the 6d chain means

| Cell | Reps | Trapped D | Trapped F | Stuck D | Stuck F |
|---|---|---|---|---|---|
| mixture 2000 r2=0.95 | 1 | 1 | 0 | 1 | 1 |
| mixture 2000 r2=0.5 | 1 | 0 | 0 | 1 | 1 |

- Trapped reps: D 1, F 0 of 2; McNemar b (D only) = 1, c (F only) = 0, one-sided p = 0.5000.
- Guard, pooled stuck rate: D 1.000, F 1.000: pass.
- Stuck rate (reported, not ruled on): McNemar b = 0, c = 0, one-sided p = 1.0000.
- With these D traps: FAIL.

**Rule 1: FAIL**

## Rule 2: 6d's harm rule, F vs D

| Cell | Estimand | Coverage loss | McNemar b / c, p | RMSE ratio (5% lower bound) | Flag |
|---|---|---|---|---|---|
| mixture 500 r2=0.5 | PATE | +0.00 | 0 / 0, 1.000 | 0.524 (0.524) |  |
| mixture 500 r2=0.5 | PATT | +0.00 | 0 / 0, 1.000 | 0.846 (0.846) |  |
| mixture 500 r2=0.5 | PATU | +0.00 | 0 / 0, 1.000 | 1.058 (1.058) |  |
| mixture 500 r2=0.95 | PATE | +0.00 | 0 / 0, 1.000 | 2.171 (2.171) | **rmse** |
| mixture 500 r2=0.95 | PATT | +0.00 | 0 / 0, 1.000 | 1.391 (1.391) | **rmse** |
| mixture 500 r2=0.95 | PATU | +0.00 | 0 / 0, 1.000 | 0.221 (0.221) |  |
| mixture 2000 r2=0.95 | PATE | +0.00 | 0 / 0, 1.000 | 1.415 (1.415) | **rmse** |
| mixture 2000 r2=0.95 | PATT | +0.00 | 0 / 0, 1.000 | 0.101 (0.101) |  |
| mixture 2000 r2=0.95 | PATU | +0.00 | 0 / 0, 1.000 | 0.286 (0.286) |  |
| mixture 2000 r2=0.5 | PATE | +0.00 | 0 / 0, 1.000 | 1.650 (1.650) | **rmse** |
| mixture 2000 r2=0.5 | PATT | +1.00 | 1 / 0, 0.500 | 1.148 (1.148) | **rmse** |
| mixture 2000 r2=0.5 | PATU | +0.00 | 0 / 0, 1.000 | 0.386 (0.386) |  |
| gaussian 500 r2=0.5 | PATE | +0.00 | 0 / 0, 1.000 | 0.927 (0.927) |  |
| gaussian 500 r2=0.5 | PATT | +0.00 | 0 / 0, 1.000 | 1.379 (1.379) | **rmse** |
| gaussian 500 r2=0.5 | PATU | +0.00 | 0 / 0, 1.000 | 1.056 (1.056) |  |
| gaussian 500 r2=0.95 | PATE | +0.00 | 0 / 0, 1.000 | 1.053 (1.053) |  |
| gaussian 500 r2=0.95 | PATT | +0.00 | 0 / 0, 1.000 | 1.030 (1.030) |  |
| gaussian 500 r2=0.95 | PATU | +0.00 | 0 / 0, 1.000 | 1.059 (1.059) |  |

Harm flags: 6 (mixture 500 r2=0.95 PATE rmse; mixture 500 r2=0.95 PATT rmse; mixture 2000 r2=0.95 PATE rmse; mixture 2000 r2=0.5 PATE rmse; mixture 2000 r2=0.5 PATT rmse; gaussian 500 r2=0.5 PATT rmse); on the n = 2000 cells: true.

**Rule 2: FAIL**

## Arm L (2× M): the split–merge rule

### D's traps from the L-window means

- D's stuck reps without a trapped chain (S): 1. Stuck under L: 1 (1.00; the bar is ≤ 0.50).
- D's trapped reps: 1. Stuck under L: 1; trapped under L: 1. (L cannot clear persistent traps by design.)

### D's traps from the 6d chain means

- D's stuck reps without a trapped chain (S): 1. Stuck under L: 1 (1.00; the bar is ≤ 0.50).
- D's trapped reps: 1. Stuck under L: 1; trapped under L: 1. (L cannot clear persistent traps by design.)

All n = 2000 reps: stuck D 1.000, L 1.000, F 1.000.

Stage 1's classes (`bench/phase7_diag_lib.jl`, from 6d's arm D):

| Class | Reps | Stuck D | Stuck L | Stuck F | median max R-hat D | L | F |
|---|---|---|---|---|---|---|---|
| slow | 1 | 1 | 1 | 1 | 2.274 | 1.618 | 1.568 |

**Split–merge rule: L cuts the stuck rate on S by less than half: a ≤ 2× ESS move would not suffice either; split–merge stays deferred, list other options**

## Trapped reps per cell (secondary; D from the L-window means)

| Cell | Reps | D | F | L |
|---|---|---|---|---|
| mixture 500 r2=0.5 | 1 | n/a | 0 | n/a |
| mixture 500 r2=0.95 | 1 | n/a | 0 | n/a |
| mixture 2000 r2=0.95 | 1 | 1 | 0 | 1 |
| mixture 2000 r2=0.5 | 1 | 0 | 0 | 0 |
| gaussian 500 r2=0.5 | 1 | n/a | 0 | n/a |
| gaussian 500 r2=0.95 | 1 | n/a | 0 | n/a |

## Outcome

- Rule 1 (trapped reps fall, D → F; guard on the stuck rate): FAIL.
- Rule 2 (harm, F vs D): FAIL.
- **Make `burnin_hold = 100` the marginal default (slopes = :common, hierarchical = true): no** (the user decides after a critique of the write-up).
- Split–merge (arm L): L does not halve the stuck rate on S.

# Phase 6c summary: phase6c_n2000

Mixture, diagnostic, n = 2000, iv = 1. Arms: H = hierarchical (C3, tier 1's :hier), N = non-hierarchical, HW / NW = the same with coefficient priors 2x wider in sd; HD = H with only the selection-intercept prior widened (sd 0.5 -> 1). Common data and chain seeds across arms. 16 tasks.

## 1. Population estimands

| r2 | arm | estimand | reps | cover pop | cover sample | width | bias (pop) | RMSE | med R-hat | R-hat > 1.1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | H | PATE | 4 | 1.000 ± 0.074 | 1.000 | 0.418 | -0.067 | 0.094 | 1.125 | 0.50 |
| 0.5 | H | PATT | 4 | 1.000 ± 0.074 | 0.750 | 0.366 | -0.072 | 0.096 | 1.008 | 0.00 |
| 0.5 | H | PATU | 4 | 1.000 ± 0.074 | 1.000 | 0.654 | -0.059 | 0.119 | 1.172 | 0.75 |
| 0.5 | HD | PATE | 4 | 1.000 ± 0.074 | 1.000 | 0.431 | -0.076 | 0.106 | 1.110 | 0.50 |
| 0.5 | HD | PATT | 4 | 1.000 ± 0.074 | 1.000 | 0.365 | -0.042 | 0.069 | 1.015 | 0.00 |
| 0.5 | HD | PATU | 4 | 1.000 ± 0.074 | 1.000 | 0.686 | -0.096 | 0.155 | 1.130 | 0.50 |
| 0.95 | H | PATE | 4 | 1.000 ± 0.074 | 1.000 | 0.220 | -0.001 | 0.027 | 1.043 | 0.00 |
| 0.95 | H | PATT | 4 | 1.000 ± 0.074 | 1.000 | 0.379 | -0.022 | 0.035 | 1.020 | 0.00 |
| 0.95 | H | PATU | 4 | 1.000 ± 0.074 | 1.000 | 0.204 | +0.010 | 0.040 | 1.100 | 0.50 |
| 0.95 | HD | PATE | 4 | 1.000 ± 0.074 | 1.000 | 0.294 | -0.015 | 0.047 | 1.045 | 0.25 |
| 0.95 | HD | PATT | 4 | 1.000 ± 0.074 | 1.000 | 0.381 | +0.013 | 0.030 | 1.024 | 0.25 |
| 0.95 | HD | PATU | 4 | 1.000 ± 0.074 | 1.000 | 0.361 | -0.040 | 0.089 | 1.094 | 0.50 |

## 2. Sample estimands (against the sample truth)

| r2 | arm | estimand | cover | width | bias | RMSE | R-hat > 1.1 |
|---|---|---|---|---|---|---|---|
| 0.5 | H | SATT | 0.750 | 0.375 | -0.066 | 0.109 | 0.00 |
| 0.5 | H | SATU | 1.000 | 0.644 | -0.054 | 0.117 | 0.75 |
| 0.5 | HD | SATT | 1.000 | 0.376 | -0.035 | 0.087 | 0.00 |
| 0.5 | HD | SATU | 1.000 | 0.680 | -0.092 | 0.157 | 0.50 |
| 0.95 | H | SATT | 1.000 | 0.397 | -0.005 | 0.024 | 0.00 |
| 0.95 | H | SATU | 1.000 | 0.175 | +0.002 | 0.021 | 0.75 |
| 0.95 | HD | SATT | 1.000 | 0.383 | +0.031 | 0.041 | 0.25 |
| 0.95 | HD | SATU | 1.000 | 0.338 | -0.050 | 0.099 | 0.50 |

## 3. Posterior and partition recovery

V_m (hyperprior variance of m; tau2_l ~ IG(3, 2 V_m,l)) as read from DesignA, per arm: H = (0.25, 1.0, 1.0); HD = (1.0, 1.0, 1.0).

| r2 | arm | k | k (≥5%) | sep | alpha | r1, r0 | m (d, 1, 0) | tau2 (d, 1, 0) | ARI | point k (≥5%) | own-type cluster: treated | controls | s / task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | H | 4.45 | 3.08 | 0.006 | 0.58 | 0.156, 0.011 | -0.18, -0.0, -0.35 | 0.47, 0.67, 1.26 | 0.438 | 3.00 | 0.439 | 1.000 | 361 |
| 0.5 | HD | 4.57 | 3.12 | 0.010 | 0.60 | 0.154, 0.011 | -0.22, -0.03, -0.35 | 1.01, 0.67, 1.24 | 0.449 | 3.00 | 0.459 | 1.000 | 364 |
| 0.95 | H | 3.48 | 3.01 | 0.002 | 0.47 | 0.011, 0.001 | -0.17, 0.04, -0.41 | 0.47, 0.62, 1.38 | 0.443 | 3.00 | 0.468 | 1.000 | 326 |
| 0.95 | HD | 3.51 | 3.03 | 0.022 | 0.48 | 0.011, 0.001 | -0.23, 0.01, -0.4 | 1.08, 0.64, 1.4 | 0.437 | 3.00 | 0.466 | 1.000 | 329 |

## 4. Co-clustering by true type (mean PSM over pairs)

| r2 | arm | T–T same | T–T across | C–C same | C–C across | T–C same | T–C across |
|---|---|---|---|---|---|---|---|
| 0.5 | H | 0.417 | 0.406 | 0.977 | 0.000 | 0.383 | 0.244 |
| 0.5 | HD | 0.425 | 0.413 | 0.969 | 0.000 | 0.382 | 0.235 |
| 0.95 | H | 0.424 | 0.412 | 0.995 | 0.000 | 0.374 | 0.239 |
| 0.95 | HD | 0.437 | 0.424 | 0.990 | 0.000 | 0.375 | 0.230 |

## 5. Counterfactual-donor purity by true type (H4)

Treated unit i of type t: share of its PSM mass over controls that falls on type-t controls; controls likewise over treated donors. In brackets: type t's share among the donors (random donors' purity).

| r2 | arm | treated t1 | treated t2 | treated t3 | controls t1 | controls t2 | controls t3 |
|---|---|---|---|---|---|---|---|
| 0.5 | H | 0.266 (0.15) | 0.564 (0.39) | 0.250 (0.46) | 0.514 (0.50) | 0.391 (0.39) | 0.164 (0.12) |
| 0.5 | HD | 0.279 (0.15) | 0.575 (0.39) | 0.235 (0.46) | 0.515 (0.50) | 0.390 (0.39) | 0.181 (0.12) |
| 0.95 | H | 0.305 (0.15) | 0.514 (0.40) | 0.265 (0.45) | 0.516 (0.49) | 0.398 (0.39) | 0.155 (0.11) |
| 0.95 | HD | 0.325 (0.15) | 0.524 (0.40) | 0.229 (0.45) | 0.519 (0.49) | 0.402 (0.39) | 0.154 (0.11) |

## 6. SATT and SATU bias by true type

SATT: share of the treated, mean (posterior mean imputed y0 − true y0) over the treated of type t, and the contribution −share × that; the contributions add up to the SATT bias (max |identity error| shown).

| r2 | arm | share t1, t2, t3 | imputed − true y0: t1 | t2 | t3 | contribution t1 | t2 | t3 | SATT bias | max abs err |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | H | 0.50, 0.39, 0.12 | +0.776 | -0.370 | -1.515 | -0.385 | +0.144 | +0.175 | -0.066 | 4e-16 |
| 0.5 | HD | 0.50, 0.39, 0.12 | +0.744 | -0.403 | -1.528 | -0.369 | +0.157 | +0.177 | -0.035 | 4e-16 |
| 0.95 | H | 0.49, 0.39, 0.11 | +0.697 | -0.436 | -1.521 | -0.345 | +0.172 | +0.168 | -0.005 | 5e-16 |
| 0.95 | HD | 0.49, 0.39, 0.11 | +0.660 | -0.471 | -1.556 | -0.326 | +0.186 | +0.171 | +0.031 | 3e-16 |

SATU: share of the controls, mean (imputed − true y1) over the controls of type t, contribution +share × that.

| r2 | arm | share t1, t2, t3 | imputed − true y1: t1 | t2 | t3 | contribution t1 | t2 | t3 | SATU bias | max abs err |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | H | 0.15, 0.39, 0.46 | +0.015 | -0.005 | -0.120 | +0.002 | -0.003 | -0.053 | -0.054 | 3e-17 |
| 0.5 | HD | 0.15, 0.39, 0.46 | +0.059 | -0.010 | -0.214 | +0.009 | -0.005 | -0.096 | -0.092 | 3e-17 |
| 0.95 | H | 0.15, 0.40, 0.45 | +0.005 | -0.005 | +0.009 | +0.001 | -0.002 | +0.004 | +0.002 | 4e-17 |
| 0.95 | HD | 0.15, 0.40, 0.45 | +0.009 | +0.001 | -0.115 | +0.001 | +0.001 | -0.052 | -0.050 | 6e-17 |

## 7. Paired comparisons with H (same data and chain seeds)

Mean of (arm − H) over the (r2, rep) pairs present in both, ± its paired se (sd of the differences / √pairs).

| r2 | arm − H | pairs | PATT bias | PATT coverage | PATT width | SATT bias |
|---|---|---|---|---|---|---|
| 0.5 | HD − H | 4 | +0.029 ± 0.007 | +0.000 ± 0.000 | -0.001 ± 0.009 | +0.030 ± 0.007 |
| 0.95 | HD − H | 4 | +0.035 ± 0.005 | +0.000 ± 0.000 | +0.002 ± 0.015 | +0.036 ± 0.005 |

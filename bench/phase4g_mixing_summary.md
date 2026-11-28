# Phase 4g stage 2 (A): collapsed move off vs on, coverage-style

n = 2000, r2 = 0.95, iv = 1.0, diagnostic = true; 120 tasks; 6000 post-burn-in draws per task (4 chains). Coverage of the population truth; MC se in parentheses. Trapped: R-hat > 1.2 with separated share > 0.04 (a chain stuck in a separated cluster; Phase 4g stage 2).

| Scenario | Estimand | Arm | Reps | Coverage | Bias | Width | RMSE | R-hat > 1.1 | ESS/1000 median (min) | Trapped | Acceptance | λ | s / task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mixture | PATE | none | 20 | 1.00 (0.00) | -0.007 | 0.408 | 0.106 | 0.30 | 13.3 (1.1) | 6 | — | — | 435 |
| mixture | PATE | outcome | 20 | 0.95 (0.05) | +0.015 | 0.594 | 0.148 | 0.40 | 22.5 (1.0) | 8 | 0.30 | 1.21 | 454 |
| mixture | PATE | all | 20 | 0.95 (0.05) | +0.014 | 0.473 | 0.073 | 0.25 | 32.6 (1.1) | 2 | 0.30 | 1.05 | 296 |
| mixture | PATT | none | 20 | 0.90 (0.07) | -0.049 | 0.635 | 0.174 | 0.35 | 55.2 (1.1) | 5 | — | — | 435 |
| mixture | PATT | outcome | 20 | 0.95 (0.05) | -0.033 | 0.564 | 0.116 | 0.40 | 58.7 (1.1) | 8 | 0.30 | 1.21 | 454 |
| mixture | PATT | all | 20 | 0.90 (0.07) | -0.055 | 0.548 | 0.127 | 0.25 | 65.4 (1.3) | 2 | 0.30 | 1.05 | 296 |
| mixture | PATU | none | 20 | 1.00 (0.00) | +0.018 | 0.546 | 0.152 | 0.55 | 4.0 (0.9) | 6 | — | — | 435 |
| mixture | PATU | outcome | 20 | 1.00 (0.00) | +0.052 | 0.871 | 0.226 | 0.40 | 8.8 (1.1) | 8 | 0.30 | 1.21 | 454 |
| mixture | PATU | all | 20 | 1.00 (0.00) | +0.058 | 0.594 | 0.151 | 0.35 | 11.3 (1.1) | 2 | 0.30 | 1.05 | 296 |
| gaussian | PATE | none | 20 | 0.95 (0.05) | -0.008 | 0.082 | 0.042 | 0.05 | 39.4 (1.1) | 1 | — | — | 397 |
| gaussian | PATE | outcome | 20 | 0.95 (0.05) | -0.009 | 0.089 | 0.046 | 0.05 | 112.0 (1.2) | 1 | 0.31 | 1.31 | 421 |
| gaussian | PATE | all | 20 | 0.95 (0.05) | -0.008 | 0.084 | 0.043 | 0.05 | 91.7 (1.1) | 1 | 0.31 | 1.11 | 225 |
| gaussian | PATT | none | 20 | 0.65 (0.11) | -0.024 | 0.124 | 0.096 | 0.05 | 96.8 (1.1) | 1 | — | — | 397 |
| gaussian | PATT | outcome | 20 | 0.65 (0.11) | -0.026 | 0.130 | 0.102 | 0.05 | 197.8 (1.1) | 1 | 0.31 | 1.31 | 421 |
| gaussian | PATT | all | 20 | 0.65 (0.11) | -0.024 | 0.128 | 0.096 | 0.05 | 176.6 (1.1) | 1 | 0.31 | 1.11 | 225 |
| gaussian | PATU | none | 20 | 0.95 (0.05) | +0.012 | 0.106 | 0.036 | 0.05 | 35.3 (1.2) | 1 | — | — | 397 |
| gaussian | PATU | outcome | 20 | 0.95 (0.05) | +0.010 | 0.102 | 0.032 | 0.05 | 101.1 (1.2) | 1 | 0.31 | 1.31 | 421 |
| gaussian | PATU | all | 20 | 0.95 (0.05) | +0.010 | 0.100 | 0.034 | 0.05 | 85.3 (1.2) | 1 | 0.31 | 1.11 | 225 |

## Paired comparisons against arm `none` (same data and chain seeds)

| Scenario | Estimand | Arm | Pairs | ESS ratio, median (IQR) | Δ width (se) | Δ |bias| (se) | R-hat > 1.1: both / only none / only arm |
|---|---|---|---|---|---|---|---|
| mixture | PATE | outcome | 20 | 1.80 (0.35–3.61) | +0.187 (0.110) | +0.039 (0.020) | 3 / 3 / 5 |
| mixture | PATE | all | 20 | 1.48 (0.69–5.20) | +0.066 (0.117) | -0.014 (0.015) | 1 / 5 / 4 |
| mixture | PATT | outcome | 20 | 0.89 (0.22–1.55) | -0.070 (0.141) | -0.019 (0.021) | 3 / 4 / 5 |
| mixture | PATT | all | 20 | 1.16 (0.77–5.15) | -0.086 (0.167) | -0.012 (0.022) | 2 / 5 / 3 |
| mixture | PATU | outcome | 20 | 1.50 (0.77–4.26) | +0.325 (0.195) | +0.060 (0.036) | 4 / 7 / 4 |
| mixture | PATU | all | 20 | 1.84 (0.93–4.49) | +0.048 (0.188) | -0.019 (0.031) | 4 / 7 / 3 |
| gaussian | PATE | outcome | 20 | 2.42 (2.17–3.46) | +0.007 (0.008) | +0.001 (0.001) | 1 / 0 / 0 |
| gaussian | PATE | all | 20 | 2.25 (2.02–2.67) | +0.002 (0.003) | +0.000 (0.000) | 1 / 0 / 0 |
| gaussian | PATT | outcome | 20 | 2.19 (1.86–2.43) | +0.006 (0.006) | +0.002 (0.001) | 1 / 0 / 0 |
| gaussian | PATT | all | 20 | 1.87 (1.46–2.30) | +0.003 (0.003) | +0.000 (0.000) | 1 / 0 / 0 |
| gaussian | PATU | outcome | 20 | 2.59 (2.17–3.49) | -0.004 (0.003) | -0.001 (0.001) | 1 / 0 / 0 |
| gaussian | PATU | all | 20 | 2.28 (1.97–3.04) | -0.006 (0.005) | -0.001 (0.001) | 1 / 0 / 0 |

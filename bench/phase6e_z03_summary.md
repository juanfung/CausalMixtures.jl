# Phase 6e part A: the collapsed move on weak-IV hedonic data (z03), many datasets

Brief: `docs/briefs/phase6e_brief.md`. Harness: `bench/phase6e_z03.jl`. This file: `bench/phase6e_z03_summary.jl`.

## model = "marginal" (20 datasets)

ESS-bulk ratio, median over datasets (bootstrap 90% CI):

| Estimand | `:all` / `:none` | `:outcome` / `:none` | `:all` / `:outcome` | ESS/s `:all` / `:none` | ESS/s `:outcome` / `:none` | median ESS `:none` / `:outcome` / `:all` |
|---|---|---|---|---|---|---|
| PATE | 3.17 (2.47–4.57) | 4.13 (2.87–4.59) | 0.91 (0.79–0.99) | 2.82 | 3.73 | 42 / 145 / 141 |
| PATT | 2.06 (1.80–2.60) | 2.31 (2.12–2.87) | 0.92 (0.81–1.08) | 1.82 | 2.07 | 61 / 146 / 124 |
| PATU | 3.81 (3.32–4.51) | 3.70 (3.34–4.64) | 0.96 (0.82–1.10) | 3.39 | 3.29 | 44 / 148 / 145 |

Datasets with PATE or PATU R-hat > 1.1: `:none` 12, `:outcome` 0, `:all` 0.

Agreement with `:none`, median over datasets of |Δ mean| / sd(`:none`) (descriptive):

| Estimand | `:outcome` | `:all` |
|---|---|---|
| PATE | 0.093 | 0.088 |
| PATT | 0.091 | 0.118 |
| PATU | 0.079 | 0.109 |

`:outcome`: acceptance (median) 0.298, λ 1.366, time ratio vs `:none` (median) 1.111.

`:all`: acceptance (median) 0.299, λ 1.138, time ratio vs `:none` (median) 1.115.

## model = "gaussian" (20 datasets)

ESS-bulk ratio, median over datasets (bootstrap 90% CI):

| Estimand | `:all` / `:none` | `:outcome` / `:none` | `:all` / `:outcome` | ESS/s `:all` / `:none` | ESS/s `:outcome` / `:none` | median ESS `:none` / `:outcome` / `:all` |
|---|---|---|---|---|---|---|
| PATE | 5.67 (4.25–6.84) | 6.20 (3.78–7.53) | 1.03 (0.88–1.16) | 2.32 | 2.58 | 27 / 160 / 143 |
| PATT | 2.84 (2.35–3.16) | 3.18 (2.76–3.65) | 0.88 (0.83–0.98) | 1.14 | 1.33 | 48 / 161 / 136 |
| PATU | 7.70 (4.86–9.61) | 8.27 (4.93–10.33) | 0.92 (0.85–0.99) | 3.20 | 3.52 | 23 / 174 / 153 |

Datasets with PATE or PATU R-hat > 1.1: `:none` 16, `:outcome` 1, `:all` 1.

Agreement with `:none`, median over datasets of |Δ mean| / sd(`:none`) (descriptive):

| Estimand | `:outcome` | `:all` |
|---|---|---|
| PATE | 0.043 | 0.092 |
| PATT | 0.126 | 0.099 |
| PATU | 0.080 | 0.066 |

`:outcome`: acceptance (median) 0.293, λ 1.245, time ratio vs `:none` (median) 2.406.

`:all`: acceptance (median) 0.296, λ 1.067, time ratio vs `:none` (median) 2.462.

## Pre-stated reading (marginal)

- (1) median `:all`/`:none` ESS ratio ≥ 1.5 on PATE, PATT and PATU: **yes**
- (2) `:outcome` clearly better than `:all`: **no**
- (3) stop and report: **no**

**Outcome:** proceed with the approved `:all` default.

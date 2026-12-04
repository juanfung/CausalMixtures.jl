# Phase 6f: `collapsed_move = :all` for the gaussian model?

Brief: `docs/briefs/phase6f_brief.md`. Harness: `bench/phase6e_z03.jl` (6f keys). This file: `bench/phase6f_summary.jl`.

r = (min-estimand ESS ratio vs `:none`) ÷ (time ratio vs `:none`), per dataset; median (bootstrap 90% CI) over datasets.

| Family | n datasets | r `:all` | r `:outcome` | min-ESS ratio `:all` | time ratio `:all` | ESS ratio `:all` PATE / PATT / PATU | R-hat > 1.1 `:none` / `:outcome` / `:all` | median min-ESS `:none` |
|---|---|---|---|---|---|---|---|---|
| z03 (not ruled on) | 20 | 2.15 (1.57–3.18) | 3.19 (1.34–3.65) | 5.29 | 2.46 | 5.67 / 2.84 / 7.70 | 16 / 1 / 1 | 22 |
| base | 20 | 1.88 (1.24–2.52) | 2.04 (1.49–3.01) | 4.15 | 1.96 | 3.04 / 2.95 / 3.58 | 3 / 0 / 0 | 77 |
| z3 | 20 | 1.43 (1.20–1.54) | 1.61 (1.46–1.70) | 3.31 | 2.50 | 3.48 / 3.47 / 1.32 | 0 / 0 / 0 | 150 |
| sim500 | 20 | 1.37 (1.12–1.85) | 1.79 (1.44–1.96) | 3.28 | 2.28 | 3.37 / 2.52 / 3.28 | 0 / 0 / 0 | 135 |
| sim2000 | 20 | 1.65 (1.29–1.85) | 1.95 (1.64–2.10) | 3.86 | 2.33 | 3.25 / 2.97 / 3.86 | 0 / 0 / 0 | 124 |

## Pre-stated rule

Median r `:all` per ruled family: base 1.88, z3 1.43, sim500 1.37, sim2000 1.65.

**Outcome: RECOMMEND `:all` as the gaussian default.**

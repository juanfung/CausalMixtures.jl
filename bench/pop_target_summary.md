# Population target: summary of `bench/pop_target.csv`

Rules: `docs/briefs/population_target_brief.md`, stated before the run; definitions in the header of `bench/pop_target_summary.jl`. Coverage is of the population truth.

Settings: n = 2000, r2 = 0.95, iv = 1.0, prior = hier, diagnostic = true, move = all, hold = auto, M = 12000, thin = 6, seed0 = 20261223.
Replications: 60 `:roy`, 60 `:skewed`, 60 `:gaussian`.

## Primary measure: PATT coverage, pooled over the cells

Under `:population`: 0.922 (166 of 180, se 0.016; threshold 0.918). No evidence of under-coverage. This does not prove 95%.

Over the 170 converged replications: 0.924. Under `:conditional`: 0.839, and 0.841 over the converged ones.

## Coverage per cell and estimand

| cell | estimand | target | reps | coverage | threshold | flag | converged: n, coverage | mean error | median half-width | ratio, all | ratio, converged |
|---|---|---|---|---|---|---|---|---|---|---|---|
| roy | PATE | conditional | 60 | 0.883 | 0.894 | * | 60, 0.883 | -0.0001 | 0.0194 | 1.527 | 1.527 |
| roy | PATE | population | 60 | 0.917 | 0.894 |  | 60, 0.917 | -0.0001 | 0.0214 | 1.684 | 1.684 |
| roy | PATT | conditional | 60 | 0.867 | 0.894 | * | 60, 0.867 | -0.0035 | 0.0163 | 1.418 | 1.418 |
| roy | PATT | population | 60 | 0.917 | 0.894 |  | 60, 0.917 | -0.0035 | 0.0211 | 1.837 | 1.837 |
| roy | PATU | conditional | 60 | 0.900 | 0.894 |  | 60, 0.900 | +0.0028 | 0.0304 | 1.676 | 1.676 |
| roy | PATU | population | 60 | 0.917 | 0.894 |  | 60, 0.917 | +0.0028 | 0.0318 | 1.757 | 1.757 |
| skewed | PATE | conditional | 60 | 0.950 | 0.894 |  | 50, 0.980 | -0.0006 | 0.0239 | 2.136 | 2.374 |
| skewed | PATE | population | 60 | 0.967 | 0.894 |  | 50, 0.980 | -0.0006 | 0.0255 | 2.278 | 2.548 |
| skewed | PATT | conditional | 60 | 0.883 | 0.894 | * | 50, 0.900 | +0.0017 | 0.0183 | 1.607 | 1.616 |
| skewed | PATT | population | 60 | 0.950 | 0.894 |  | 50, 0.960 | +0.0017 | 0.0230 | 2.023 | 2.046 |
| skewed | PATU | conditional | 60 | 0.900 | 0.894 |  | 50, 0.920 | -0.0025 | 0.0380 | 1.921 | 2.109 |
| skewed | PATU | population | 60 | 0.900 | 0.894 |  | 50, 0.920 | -0.0025 | 0.0388 | 1.959 | 2.187 |
| gaussian | PATE | conditional | 60 | 0.850 | 0.894 | * | 60, 0.850 | +0.0026 | 0.0224 | 1.679 | 1.679 |
| gaussian | PATE | population | 60 | 0.883 | 0.894 | * | 60, 0.883 | +0.0026 | 0.0241 | 1.805 | 1.805 |
| gaussian | PATT | conditional | 60 | 0.767 | 0.894 | * | 60, 0.767 | +0.0011 | 0.0188 | 1.322 | 1.322 |
| gaussian | PATT | population | 60 | 0.900 | 0.894 |  | 60, 0.900 | +0.0010 | 0.0237 | 1.663 | 1.663 |
| gaussian | PATU | conditional | 60 | 0.917 | 0.894 |  | 60, 0.917 | +0.0037 | 0.0350 | 1.720 | 1.720 |
| gaussian | PATU | population | 60 | 0.917 | 0.894 |  | 60, 0.917 | +0.0037 | 0.0365 | 1.793 | 1.793 |

### Cells flagged `*` under `:population`

- `:gaussian`, PATE: undetermined (chance included).

### What the per-cell flag can detect

Probability that a cell-estimand is not flagged, at each cell's number of replications.

| true coverage | `:roy` | `:skewed` | `:gaussian` | all 3 cells |
|---|---|---|---|---|
| 0.95 | 0.97 | 0.97 | 0.97 | 0.91 |
| 0.92 | 0.80 | 0.80 | 0.80 | 0.51 |
| 0.90 | 0.61 | 0.61 | 0.61 | 0.22 |
| 0.85 | 0.18 | 0.18 | 0.18 | 0.01 |

## Paired comparison (descriptive)

The same fits under both targets. No test is used.

| cell | estimand | both cover | only `:population` | only `:conditional` | neither | median width ratio |
|---|---|---|---|---|---|---|
| roy | PATE | 53 | 2 | 0 | 5 | 1.100 |
| roy | PATT | 52 | 3 | 0 | 5 | 1.286 |
| roy | PATU | 54 | 1 | 0 | 5 | 1.042 |
| skewed | PATE | 57 | 1 | 0 | 2 | 1.065 |
| skewed | PATT | 53 | 4 | 0 | 3 | 1.263 |
| skewed | PATU | 54 | 0 | 0 | 6 | 1.032 |
| gaussian | PATE | 51 | 2 | 0 | 7 | 1.073 |
| gaussian | PATT | 46 | 8 | 0 | 6 | 1.250 |
| gaussian | PATU | 55 | 0 | 0 | 5 | 1.037 |
| pooled | PATE | 161 | 5 | 0 | 14 | 1.077 |
| pooled | PATT | 151 | 15 | 0 | 14 | 1.265 |
| pooled | PATU | 163 | 1 | 0 | 16 | 1.037 |

## Check of the prediction: median PATT width ratio in 1.15-1.4

- `:roy`: 1.286, inside.
- `:skewed`: 1.263, inside.
- `:gaussian`: 1.250, inside.

## Mixing (conditional R-hat) and time

| cell | reps | stuck | converged | median max R-hat | s/rep mean | s/rep max |
|---|---|---|---|---|---|---|
| roy | 60 | 0 | 60 | 1.005 | 435 | 518 |
| skewed | 60 | 2 | 50 | 1.014 | 512 | 554 |
| gaussian | 60 | 0 | 60 | 1.004 | 462 | 515 |

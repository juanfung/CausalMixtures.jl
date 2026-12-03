# Phase 6d: `sd_intercept_d` × `collapsed_move`, a factorial coverage run

Recorded 2026-12-03 on an Apple M2, Julia 1.12.0, with 8 single-threaded processes.

- **Brief:** `docs/briefs/phase6d_brief.md`. It was revised after a plan critique, and its
  decision rules were fixed before the run.
- **Code:** `bench/phase6d.jl` (reviewed and smoke-tested before launch), `bench/phase6d_run.sh`,
  `bench/phase6d_check.jl`.
- **Summary script:** `bench/phase6d_summary.jl`, giving `bench/phase6d_summary.md`, which has all
  the tables.
- **Run:** 10:41–17:37. 1700 tasks and 5100 rows; 0 failed.
- **Bit-for-bit check:** arm C reproduced tier 1 exactly in all 6 cells (54 rows,
  `bench/phase6d_check_output.txt`). So tier 1's rows serve as arm C for reps 1–100.

**Arms:**

| Arm | `sd_intercept_d` | `collapsed_move` |
|---|---|---|
| C | 0.5 (C3) | none |
| D | 0.5 | `:all` |
| H | 1 | none |
| HD | 1 | `:all` |

Common random numbers throughout. Cells: mixture n = 500 (r2 0.5, 0.95), mixture n = 2000 (0.95,
0.5), gaussian n = 500 (0.5, 0.95).

**The summary script was written after the run finished**, not reviewed before it. Its
interpretations of the brief's rules are stated in its header:
- the one-sided bootstrap 5% bound;
- the harm-flag target cells;
- a paired |error| test for "bias reduced".

## Results

**Stuck rate** (PATE or PATU R-hat > 1.1) and **PATT coverage**:

| Cell | Stuck C / D / H / HD | PATT coverage C / D / H / HD | PATT bias C / H / HD |
|---|---|---|---|
| mixture 500, r2 0.5 | 0.06 / 0.02 / 0.09 / 0.01 | 0.83 / 0.84 / 0.92 / **0.94** | −0.21 / −0.09 / −0.10 |
| mixture 500, r2 0.95 (150 reps) | 0.34 / 0.22 / 0.45 / 0.33 | 0.86 / 0.86 / 0.92 / **0.94** | −0.17 / −0.05 / −0.04 |
| mixture 2000, r2 0.95 (60) | 0.70 / 0.43 / 0.70 / 0.57 | 0.93 / 0.97 / 0.98 / 0.97 | −0.06 / −0.02 / +0.01 |
| mixture 2000, r2 0.5 (40) | 0.50 / 0.28 / 0.62 / 0.38 | 0.80 / 0.82 / 0.80 / 0.85 | −0.05 / −0.02 / −0.03 |
| gaussian 500, r2 0.5 | 0.01 / 0.01 / 0.07 / 0.02 | 0.96 / 0.96 / 0.95 / 0.96 | ≈ −0.01 in all arms |
| gaussian 500, r2 0.95 | 0.04 / 0.01 / 0.01 / 0.02 | 0.89 / 0.90 / 0.90 / 0.91 | ≈ −0.01 in all arms |

### Rule 1: the move (`:all`), decided within each sd level

| | D vs C (sd 0.5) | HD vs H (sd 1) |
|---|---|---|
| Gaussian ESS ratio (median, PATE / PATT / PATU) | 1.60 / 1.60 / 1.62 and 2.29 / 1.96 / 2.30 | 1.57 / **1.49** / 1.66 and 2.01 / 1.87 / 2.10 |
| Stuck rate, mixture cells pooled (350 pairs) | **−0.134** (se 0.028; p < 0.001) | **−0.123** (se 0.027; p < 0.001) |
| Harm flags | 1, off-target: mixture 2000 r2 0.95 PATU RMSE ratio 1.52 (5% bound 1.04) | 0 |
| **Rule** | **PASS** | **FAIL**, on one ESS ratio: 1.49 against the 1.5 threshold |

**`:all` lowers the stuck rate significantly** in this run: 13 points pooled, and 20–27 points in
the mixture cells that get stuck most. In 4g, 20 reps and 10 continuations could not detect this.

### Rule 2: `sd_intercept_d = 1`, decided within each move level

| | H vs C (no move) | HD vs D (`:all`) |
|---|---|---|
| Mixture n = 500 PATT \|error\| change | −0.072 and −0.056 (p < 0.0001) | −0.082 and −0.055 (p < 0.0001) |
| Mixture n = 500 PATT coverage | 0.83 → 0.92, 0.86 → 0.92 | 0.84 → 0.94, 0.86 → 0.94 |
| Stuck rate, pooled | +0.069, upper bound +0.114: **FAIL** | +0.080, upper bound +0.123: **FAIL** |
| Harm flags | 2: PATU RMSE at both mixture n = 2000 cells (1.71, 1.13): **FAIL** | 0 |
| **Rule** | **FAIL** | **FAIL**, on the stuck rate only |

**Interaction** (HD − H − D + C), small:
- PATT coverage: −0.05 to +0.03;
- stuck rate: −0.05 to +0.13 (the +0.13 is in mixture 2000 r2 0.95).

## Outcome under the pre-stated rules

- Move rule: pass at sd 0.5, fail at sd 1. sd rule: fail under both move levels.
- So the brief's table gives **default `collapsed_move = :all`, with `sd_intercept_d` kept at
  0.5**.
- This needs the user's decision after a critique of this write-up. No default has changed.

## Outside the pre-stated rules (exploratory; for the user's judgement, not a rule outcome)

- **HD against C**, i.e. changing both defaults at once, was not a pre-stated contrast. HD has the
  sd benefit:
  - PATT coverage 0.83 → 0.94 and 0.86 → 0.94;
  - bias −0.21 → −0.10 and −0.17 → −0.04.
- **HD's stuck rate is not above C's in any cell:** 0.06 → 0.01, 0.34 → 0.33, 0.70 → 0.57,
  0.50 → 0.38, 0.01 → 0.02, 0.04 → 0.02. The move offsets the sd prior's mixing cost.
- **The sd rule's stuck comparison is HD vs D,** which charges sd = 1 for not keeping all of the
  move's gain.
- **The move's failure at sd 1** is a single ESS ratio of 1.49 against 1.5.

**Still open:**
- **Mixture n = 2000 mixing is poor in every arm:** stuck 0.43–0.70. This is the separation trap
  and slow label mixing.
- **Mixture n = 2000 r2 0.5 PATT coverage** is 0.80–0.85 in every arm. With 40 reps the MC se is
  0.06, but it is below nominal.
- **The `:all` vs `:outcome` gap on weak-instrument hedonic data** still needs the planned
  multi-seed z03 check before `:all` becomes a default for `gaussian`-model users.

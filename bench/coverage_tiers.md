# Coverage tiers 2–4 and 1b

Brief: `docs/briefs/coverage_tiers_brief.md` (design, rules and summary fixed before the run).
Harness at commit `e8800e3`. Main run 2026-12-16, 08:56 to 21:51 (12 h 55 min, 8 processes;
`bench/logs/cov_tiers_launcher.log`). Pilot: `bench/cov_pilotT_summary.md`.

## What ran

One arm, the fit a user gets from the README: `InputParams(M = 12000, thin = 6, verbose = false)`,
everything else default (`marginal`, `sigma_scale = :hier`, `collapsed_move = :all`,
`burnin_hold = :auto`), `setup_default_priors(raw)`, 4 chains, burn-in 500 saved draws (3000
sweeps), `effects(...; n_g0 = 5)`. All cells n = 2000.

| Tier | Cells | Reps per cell | File |
|---|---|---|---|
| 2, misspecification | `:skewed`, `:roy` × r2 {0.5, 0.95}; diagnostic; iv = 1 | 60 | `bench/cov_t2_misspec_summary.md` |
| 3, realistic | `:gaussian`, `:mixture`, r2 = 0.7; realistic mode | 50 | `bench/cov_t3_realistic_summary.md` |
| 4, weak instrument | `:weak_iv` (iv = 0.2), `:gaussian` with iv = 0.1, × r2 {0.5, 0.95}; diagnostic | 60 | `bench/cov_t4_weakiv_summary.md` |
| 1b | `:mixture`, r2 = 0.95, tier 1's `:hier` seeds | 100 | `bench/cov_t1b_mixture_summary.md` |

The per-rep rows are in `bench/cov_t*.shard*.csv`.

**Run health** (from `bench/logs/cov_tiers_launcher.log` and `bench/logs/cov_tiers_shard*.log`).
All 680 reps finished, with no failed tasks, no crashed processes and no `effects` burn-in
warnings. Ten fits warned that 5.1–8.8% of units sat in separated clusters; the cell means of the
separated share are all ≤ 0.005. Eight warnings are a harmless soft-scope notice from the resume
check (`bench/coverage.jl:143`).

## Results

Population-truth coverage of the 95% intervals, PATE / PATT / PATU. Flags follow the brief: `*`
is below 0.95 − 2 se (0.894 at 60 reps, 0.888 at 50, 0.906 at 100); `c` is 0.99 or above.

| Tier | Cell | Coverage | Sample-truth coverage | PATE width (mean) | Stuck | Converged reps | Flags |
|---|---|---|---|---|---|---|---|
| 2 | roy, r2 0.5 | 1.00 / 0.95 / 1.00 | 1.00 / 0.95 / 1.00 | 0.170 | 0.00 | 60 | PATE, PATU `c` |
| 2 | roy, r2 0.95 | 0.93 / **0.78** / 0.97 | 0.95 / 0.97 / 0.98 | 0.038 | 0.00 | 60 | PATT `*` |
| 2 | skewed, r2 0.5 | 0.97 / 0.97 / 0.98 | 0.98 / 0.98 / 0.98 | 0.217 | 0.00 | 57 | |
| 2 | skewed, r2 0.95 | 0.93 / **0.83** / 0.95 | 0.98 / 0.95 / 0.97 | 0.047 | 0.05 | 50 | PATT `*` |
| 3 | gaussian, r2 0.7 | 0.94 / 0.92 / 0.98 | 0.96 / 0.96 / 0.98 | 0.103 | 0.02 | 48 | |
| 3 | mixture, r2 0.7 | 0.94 / 0.88 / 0.96 | 0.94 / 0.94 / 0.96 | 0.121 | 0.02 | 48 | PATT `*`, marginal (tier 3: not a finding) |
| 4 | gaussian iv 0.1, r2 0.5 | 1.00 / 0.98 / 0.98 | 1.00 / 0.98 / 0.98 | 0.707 | 0.08 | 21 | PATE `c` |
| 4 | gaussian iv 0.1, r2 0.95 | 0.98 / 0.97 / 0.97 | 0.98 / 0.98 / 0.97 | 0.152 | 0.03 | 41 | |
| 4 | weak_iv, r2 0.5 | 0.98 / 0.97 / 0.98 | 0.98 / 0.95 / 0.98 | 0.588 | 0.12 | 35 | |
| 4 | weak_iv, r2 0.95 | 0.98 / 0.97 / 0.97 | 0.98 / 0.97 / 0.97 | 0.129 | 0.00 | 51 | |
| 1b | mixture, r2 0.95 | 1.00 / 0.94 / 0.99 | 0.99 / 0.92 / 1.00 | 0.215 | 0.07 | 69 | PATE, PATU `c` |

Stuck: PATE or PATU R-hat > 1.1. Converged: max R-hat over the three estimands < 1.05 (of 60, 50
or 100 reps). No rep in any tier was trapped under either definition (Phase 7 or Phase 6d). Bias,
RMSE, interval score, R-hat, ESS and the per-cell fit numbers are in the summary files. Widths
there and here are means over reps.

## Findings

### 1. At r2 = 0.95, PATT intervals are too narrow for the population PATT (tier 2)

- Two flags: `:roy` 0.783 and `:skewed` 0.833, at 60 reps each (threshold 0.894). Neither is
  within 1 se of the threshold.
- **Rule verdict: model problem, under-covered.** Over the converged reps (60 and 50, both ≥ 30)
  coverage is still 0.783 and 0.800. The bias is negligible: −0.0004 and +0.0015, against median
  half-widths of 0.016 and 0.018.
- **Mechanism (post hoc, not a pre-stated rule).** `effects` computes PATT as the mixture's
  effect on the treated, TT(x, w), averaged over the covariates of the sample's treated units
  (`src/effects.jl:15`). The interval holds those covariates fixed. The population PATT averages
  over the population's treated units, and the sample's treated covariates vary from sample to
  sample; the interval leaves that variation out. Over the reps:

  | Cell | sd(estimate − sample truth) | sd(sample truth − population truth) | sd(estimate − population truth) | median half-width |
  |---|---|---|---|---|
  | roy, r2 0.95 | 0.0080 | 0.0068 | 0.0110 | 0.0160 |
  | skewed, r2 0.95 | 0.0106 | 0.0092 | 0.0138 | 0.0181 |

  The median half-width is 2.0 and 1.7 sd of the error against the sample truth (sample-truth
  coverage 0.967 and 0.950). Against the population truth it is 1.45 and 1.31 sd, which by a
  normal approximation gives about 85% and 81% coverage. The observed 78% and 83% are close.
  An independent check on 400 simulated samples (by the critique) found the covariate part of
  sd(sample − population PATT) to be about 0.007 and the rest about 0.003, so the covariates
  dominate.
- **It is not caused by the misspecification.** The covariate part is about the same on `:roy`
  and `:gaussian` data (0.0072 and 0.0077 in the same check), and `:skewed` has no selection on
  gains. Tier 1 showed it on Gaussian data at r2 = 0.95: `:hier` PATT covered the population
  truth at 0.91 (threshold 0.906) and the sample truth at 0.97 (`bench/phase6b.md`). It shows
  when the intervals are narrow, which is when the covariates explain most of the outcome. At
  r2 = 0.5 the same cells cover 0.95 and 0.97.
- **Why PATT and not PATE or PATU.** PATT averages over about 860 treated units, against 2000 for
  PATE and about 1140 for PATU, so its sample-to-population spread is the largest (about 0.007
  against 0.005), while its interval is the narrowest. PATE and PATU half-widths are 1.9–2.1 sd of
  the error against the population truth, close to nominal.
- Apart from this, misspecification did not hurt. PATE and PATU cover 0.93–1.00, |bias| ≤ 0.006
  everywhere in tier 2, and no `:roy` rep was stuck or trapped.

### 2. Conservative cells (`c`)

The brief asks for these with their widths. The ratio is the median half-width over the sd of the
error against the population truth (about 2 for a calibrated 95% interval).

| Cell | Estimand | Coverage | Mean width | Half-width / error sd | Median R-hat |
|---|---|---|---|---|---|
| roy, r2 0.5 | PATE | 1.000 | 0.170 | 2.4 | 1.005 |
| roy, r2 0.5 | PATU | 1.000 | 0.266 | 2.4 | 1.005 |
| gaussian iv 0.1, r2 0.5 | PATE | 1.000 | 0.707 | 2.8 | 1.051 |
| 1b mixture, r2 0.95 | PATE | 1.000 | 0.215 | 2.4 | 1.013 |
| 1b mixture, r2 0.95 | PATU | 0.990 | 0.197 | 2.8 | 1.030 |

On `:roy` at r2 0.5 this is not between-chain inflation: no rep is stuck. In tier 1b the converged
reps still cover 1.000 (PATE) and 0.986 (PATU). The intervals are wider than needed in these
cells; for the user that errs on the safe side.

### 3. Realistic effect sizes: no finding (tier 3)

Only coverage below 0.85 counts as a finding in tier 3. The lowest is mixture PATT at 0.88, which
the summary flags as marginal. Gaussian coverage is 0.94 / 0.92 / 0.98.

### 4. Weak instruments: coverage holds, at the cost of width and mixing (tier 4)

- No cell is flagged. Population-truth coverage is 0.97–1.00 for every estimand, sample-truth
  coverage 0.95–1.00. Those figures include the reps that did not converge.
- Median first-stage F is 6–7 for `:gaussian` with iv = 0.1 (a weak instrument) and 24 for
  `:weak_iv` (only moderately weak).
- By F tercile there is no drop in the weakest third: F 0.2–7.9 across all tier 4 cells covers
  1.00 / 0.975 / 0.975. The two low tercile values, PATT 0.90 in the top `:weak_iv` tercile at
  both r2, rest on 20 reps each.
- The price is width. The median PATE interval is 0.59–0.70 at r2 = 0.5 and 0.13–0.15 at
  r2 = 0.95, about three times tier 1's Gaussian cells with iv = 1 (medians 0.20 and 0.045). That
  comparison crosses arms (tier 1: M = 6000, no move, no hold) as well as instruments.
- Mixing is slower. Median R-hat is 1.02–1.05, median bulk ESS 85–214 (tier 2: 290–1300), 0–12%
  of reps are stuck, and only 21–51 of 60 reps are converged.
- PATT and PATU move in opposite directions at r2 = 0.5: bias −0.06 to −0.09 and +0.12. Both are
  under half of the median half-width (0.27–0.32 and 0.44–0.51).

### 5. Tier 1's hardest cell under the current defaults (tier 1b)

- On the same 100 datasets as tier 1's `:hier` cell, the share of stuck reps falls from 72/100
  (move off, no hold, M = 6000) to 7/100 (Wilson 95% interval 0.03–0.14). No rep is trapped
  (0/100, interval 0.00–0.04).
- Coverage is unchanged: 1.00 / 0.94 / 0.99 against tier 1's 0.99 / 0.93 / 1.00. McNemar p = 1.000
  for each estimand; the two arms disagree on at most one rep per estimand.
- The arms differ in the move, the hold and M at once, so this does not say which change did it.
- Mixing is still slower than elsewhere: 31 of the 100 reps have max R-hat ≥ 1.05, and PATU's
  median bulk ESS is 108.

## Timing

| Tier | Mean s/rep | Max s/rep |
|---|---|---|
| 2 | 585 | 844 |
| 3 | 553 | 747 |
| 4 | 499 | 630 |
| 1b | 531 | 577 |

Seconds per rep per process: 4 chains of 12000 sweeps and `effects`, with 8 processes running at
once. `:skewed` at r2 = 0.5 is the slowest cell (mean 669 s).

## What goes into the docs

No default changes. The brief rules that out for this phase.

- **README, Treatment effects.** `patt` and `patu` average the model's effect over the covariates
  of the sample's treated and untreated units. Their intervals leave out how those covariates vary
  from sample to sample, so when the covariates explain most of the outcome they can be too narrow
  for the population PATT. In simulations at r2 = 0.95, the 95% intervals covered the population
  PATT in 78–83% of runs on skewed or selection-on-gains data, and 91% on Gaussian data.
- **README, Formulas and instruments.** With a weak instrument (median first-stage F 6–24 in the
  simulations), the 95% intervals still covered 97–100%, counting fits whose max R-hat was 1.05 or
  more, which were between a sixth and two thirds of them. The intervals were about three times as wide as with a
  strong instrument, and the chains mixed more slowly. Check R-hat.
- **Math doc §5.3.** Add tiers 2–4 and 1b, with the numbers above.
- **Math doc §5.5.**
  - Replace the bullet "Coverage tiers 2–4 … have not been run" with finding 1.
  - Replace "coverage there has not been measured" in the weak-instrument bullet with finding 4.
  - Add tier 1b's stuck share (7/100 at M = 12000) next to the M = 6000 bullet. That bullet
    describes a different set of reps (Phase 7, r2 0.5 and 0.95), so it stays.

**Possible follow-up for the user (not proposed as a default change).** An option in `effects` to
add the covariate sampling variance to PATT and PATU, for example by resampling the treated units'
covariates per draw, would give intervals for the population target. That is an estimand choice,
so it goes to the user rather than into this phase.

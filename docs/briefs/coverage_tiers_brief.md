# Coverage tiers 2–4 under the current defaults

Written 2026-12-16 and revised the same day after a plan critique (adopted; summary at the end).
The user approved tiers 2–4 in principle (2026-12-14) and asked to be consulted before any compute
over one hour. This brief fixes the design, the rules and the summary before anything runs. The
number of replications per cell is chosen by the user after the pilot measures the cost.

## Why

Tier 1 (`bench/phase6b.md`) checked coverage on `:gaussian` and `:mixture` data with the defaults
of that time: fixed or learned Σ scale, no collapsed move, no burn-in hold, M = 6000. Since then
the defaults became `sigma_scale = :hier`, `collapsed_move = :all` and `burnin_hold = :auto`,
`marginal` became the default model, and the README tells users to start at M = 12000 (thin 6) for
n ≈ 2000. Nothing has checked coverage on data the model does not describe (skewed errors,
selection on gains), on realistic effect sizes, or with a weak instrument (math doc §5.5).

This phase is evidence for the documentation. **No default changes as a result of it.** A failure
becomes a stated limitation in the README and the math document, and, if it looks fixable, a
proposed follow-up phase that goes to the user.

## Design

**The arm.** One arm everywhere: the fit a user gets by following the README. `InputParams(M = M,
thin = thin, verbose = false)` in keyword form, everything else default (`model = "marginal"`,
`scale_data = (true, true)`, `slopes = :common`, `hierarchical = true`, `sigma_scale = :hier`,
`collapsed_move = :all`, `collapsed_adapt = 1000`, `burnin_hold = :auto`), with
`setup_default_priors(raw)`. 4 chains per replication, M = 12000, thin 6, 2000 saved draws per
chain. Burn-in is the larger of 25% of saved draws (3000 sweeps) and `cld(1000, thin)` saved draws;
it covers the move's adaptation and the hold's 500 sweeps. `effects(...; n_g0 = 5)`, kept at 5
(the `effects` default is 20) for comparability with tier 1. All cells n = 2000.

| Tier | Cells | Cells × reps (to be chosen) |
|---|---|---|
| 2 (misspecification) | `:skewed`, `:roy` × r2 {0.5, 0.95}; diagnostic; iv = 1 | 4 × R2 |
| 3 (realistic) | `:gaussian`, `:mixture`, r2 = 0.7; realistic mode (`diagnostic = false`); iv = 1 | 2 × 50 |
| 4 (weak instrument) | `:weak_iv` (pass `iv = 0.2`, which the simulator uses anyway) and `:gaussian` with `iv = 0.1`, × r2 {0.5, 0.95}; diagnostic | 4 × R4 |
| 1b | `:mixture`, r2 = 0.95; diagnostic; iv = 1 | 1 × 100 |

**Tier 4.** The critique simulated 20 datasets: `:weak_iv` has median first-stage F about 29 (range
8–54) at n = 2000, which is a moderately weak instrument, not a weak one. `:gaussian` with
`iv = 0.1` gives F about 7. Both are run, and the summary also reports tier 4 coverage by tercile of
`first_stage_F`. `iv` must be passed explicitly for `:weak_iv` (0.2): the CSV column and the seed
key record the value passed, not the one the simulator uses.

**Tier 1b.** Tier 1's hardest cell (`mixture`, 2000, 0.95) under the current defaults at M = 12000.
It uses tier 1's `:hier` cell's seeds, so its data equal tier 1's rep for rep (the cell key is
`mixture|2000|0.95|1.0|hier|true`, verified by the critique). It answers: what coverage and what
stuck and trapped rates does a user following the README get on this cell? It is not the open item
from Phase 7 stage 6, which concerned 6d's reps at r2 0.5 and 0.95.

**Cost.** Tier 1 ran 270–277 s per rep per process on gaussian and 353–407 s on mixture at
M = 6000. At M = 12000 with the move, expect about 650–900 s per rep per process; `:skewed` likely
costs like mixture. On 8 processes that is roughly 80–115 s of wall clock per rep. The pilot
measures it per tier; budgets use the per-tier maximum, not the mean. Options (R2, R4) go to the
user after the pilot; 60 reps per cell gives MC se about 0.028, 100 gives 0.022.

## Harness changes (`bench/coverage.jl`)

- **Keys that must not change:** `cellkey` and the seed formula (coverage.jl:58, 94). New settings
  never enter them, or the tier 1b seed match breaks.
- **`hold=0|auto`** (default `0`, so recorded tiers still reproduce). Recorded as a CSV column. As
  with `move`: one file set holds one value, a file without the column counts as `0`, and a
  mismatch stops with an error.
- **`M` and `thin` columns**, with the same mismatch guard (a file without them is tier-1-era,
  M = 6000 unless its file name says otherwise; simplest is to guard only new files and never append
  to old ones).
- **`defaults=true`**: builds `InputParams(M = M, thin = thin, verbose = false)` (keyword form; the
  3-argument positional form would give `dpm`). It requires `prior=hier move=all hold=auto` on the
  command line, else error, so the CSV describes what ran.
- **Per-chain columns** for the trap definitions, as `bench/phase7_confirm.jl:88-90` writes them:
  `chain_means`, `chain_sds` (per estimand, `;`-separated) and `chain_sep` (per-chain separated
  share).
- **Burn-in:** unchanged rule; add an assert that it covers `hold_sweeps(p)`.
- **File names:** one out file per tier with no shared prefixes, e.g. `bench/cov_t2_misspec.csv`,
  `bench/cov_t3_realistic.csv`, `bench/cov_t4_weakiv.csv`, `bench/cov_t1b_mixture.csv`, and
  `bench/cov_pilotT.csv` for the pilot (resume and summary pick up every CSV starting with the base
  name; `coverage_pilot` already swallows `coverage_pilot2`).
- **Identity checks** (output kept in `bench/coverage_tiers_checks.txt`):
  1. Old calls are unchanged: rerun tier 1 reps 1–2 of `mixture`, 2000, 0.95, `hier`, move none,
     hold 0, M = 6000, and compare with the recorded shard rows by column name (the old files lack
     the new columns), all columns except `secs`.
  2. `defaults=true` equals `prior=hier move=all hold=auto` for 1 rep of one cell, all columns
     except `secs`.

**`bench/coverage_summary.jl`**: split cells by `move`, `hold` and `M` in a fixed column order (the
header is currently overwritten per file, coverage_summary.jl:29). Per cell and estimand, print:
reps; population and sample-truth coverage with MC se; width; bias; RMSE; interval score; median
R-hat; median bulk ESS; stuck and trapped shares; coverage over converged reps (max R-hat < 1.05)
with their count; and the flags below. Tier 4 also by F tercile. Tier 1b also paired with tier 1's
`:hier` rows. Write it and run it on the pilot CSV **before** the main run.

**Run script** `bench/coverage_tiers_run.sh`, in the style of `bench/phase6d_run.sh`: refuses to
start on a dirty tree, K = 8 single-threaded processes, takes the tier list as an argument, and at
the end counts FAILED lines and crashed processes.

## Pilot (about 25 minutes, no approval needed)

2 reps per cell of every tier, to `bench/cov_pilotT.csv`. It checks that every scenario runs, that
no `effects` burn-in warning appears, and it measures seconds per rep per tier (report the max and
the mean). The measured times go to the user with the compute options.

## Rules, stated before the run

Per cell and estimand (PATE, PATT, PATU), with S reps and se = sqrt(0.95 · 0.05 / S):
- **Coverage flag `*`:** population coverage below 0.95 − 2 se (0.906 at 100 reps, 0.894 at 60,
  0.888 at 50). With about 30 cell-estimand tests, about 0.7 false flags are expected, so a lone flag
  within 1 se of the threshold is reported as marginal.
- **Conservative mark `c`:** coverage ≥ 0.99, reported with the width (tier 1 had 1.00s from
  between-chain inflation).
- **Sample-truth coverage** is reported next to the population coverage; flags use the population
  truth, as in tier 1.
- **Mixing:**
  - stuck: PATE or PATU R-hat > 1.1 (the Phase 6d and 7 definition);
  - trapped (primary): the Phase 7 definition, computed from the per-chain columns as
    `bench/phase7_confirm_summary.jl:13-16` does: a chain whose PATE or PATU mean is more than
    3·s_other from the median of the rep's other three chains (s_other = the square root of the
    mean of the other three chains' within-chain posterior variances), and whose post-burn-in mean
    separated share is > 0.10; a rep is trapped if any chain is;
  - trapped (secondary): the Phase 6d definition, max R-hat over PATE and PATU > 1.2 and some chain's
    separated share > 0.10.
- **Mixing or model.** For a flagged cell, compute coverage over the converged reps (max R-hat over
  the three estimands < 1.05). If that subset has at least 30 reps and its coverage is at or above
  0.95 − 2 se at its own size, the cell is called a **mixing problem**. If it is also below, a
  **model problem**. With fewer than 30 converged reps, **undetermined**.
- **Bias or width.** For a model problem: |bias| > half the median interval half-width means
  **biased**, otherwise **under-covered** (intervals too narrow).
- **Tier 3** is a spot check (ATE about 0.05, wide intervals): the same numbers are reported, but only
  coverage below 0.85 is written up as a finding.
- **Tier 4** also reports coverage by F tercile, descriptively.
- **Tier 1b:** stuck and trapped shares with Wilson 95% intervals; coverage; and, paired with tier
  1's `:hier` rows (same data), a McNemar table of covered/not covered per estimand. Descriptive
  only: the arms differ in move, hold and M at once.

No rule can change a default. Each finding becomes a sentence in math doc §5.3/§5.5 and the README
limitations, with the number.

## Write-up

`bench/coverage_tiers.md`: design, the generated summary tables, the findings under the rules,
timing, and what goes into the docs. A fresh-context critique of its conclusions comes before the
doc edits. The doc edits follow the Style section of `docs/briefs/docs_v1_brief.md`.

## Out of scope

- n = 500 cells (tier 1 covered n = 500 for gaussian and mixture; misspecification at n = 500 can be
  a later tier if n = 2000 shows problems).
- A Heckman two-step baseline on tier 2's data (useful for the paper; a separate small task).

## Rules for the implementer

- Work in a worktree from `sampler-rewrite` at this brief's commit; small commits; never push.
- Commit trailer exactly:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01BCojx6TzNywCRbaWNXivA4`
- Python only through `uv run`.
- Do not change anything in `src/`. If the harness needs a package change, stop and report.
- Deliver: the harness and summary changes, the identity-check output, the run script, the pilot
  CSV and its summary, and measured seconds per rep per tier. Do not start the main run.

## Review (the gate)

A fresh-context reviewer reads the harness diff, the summary and the run script before launch: the
defaults arm really is the defaults, seeds match tier 1 where claimed, the burn-in covers adaptation
and hold, resume and shard logic still skip finished pairs, file sets cannot mix, and the summary
computes what the rules say.

## Plan critique (fresh context), as adopted

1. Tiers 2 and 3 ran M = 6000, below the README's M = 12000 for n ≈ 2000, confounding model failure
   with short chains. Now M = 12000 everywhere; reps chosen after the pilot.
2. `:weak_iv` has median F about 29 at n = 2000. Added `:gaussian` with `iv = 0.1` (F about 7);
   coverage by F tercile; `iv = 0.2` passed explicitly so rows are labelled right.
3. Stuck and trapped now match Phases 6d and 7 (PATE/PATU; Phase 7 trap definition primary, 6d
   secondary); per-chain columns added; tier 1b's question reworded.
4. The converged-subset rule is now decidable (threshold at its own size, at least 30 reps); tier 1
   split at 1.1, not 1.05, so "as tier 1 did" was removed.
5. File sets: per-tier names with no shared prefixes; `M`/`thin` columns with a guard; `cellkey` and
   seeds frozen. The tier 1b seed claim was verified.
6. Keyword-form `InputParams`; a defaults-vs-explicit identity check; comparison by column name;
   fixed column order in the summary.
7. Burn-in rule confirmed adequate.
8. Timing raised (650–900 s per rep per process at M = 12000); pilot 25 min; budget from the max.
9. `n_g0 = 5` justified; flag thresholds now 0.95 − 2 se at each size; false-flag rate stated.
10. Added: tier 1b paired McNemar, conservative mark, median ESS, interval score, sample-truth
    coverage. The Heckman baseline is out of scope.

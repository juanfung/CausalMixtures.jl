# Phase 6f brief: `collapsed_move = :all` as the gaussian-model default?

*2026-12-04. Draft for the plan critique (phase gate step 0).*

## Question and status

Phase 6e part A (z03, 20 weak-IV datasets, n = 500) found that, for `model = "gaussian"`:
- `:all` gave 5.7 / 2.8 / 7.7× ESS (PATE / PATT / PATU);
- R-hat failures dropped from 16 datasets to 1;
- the move costs ×2.46 time;
- ESS per second improved ×2.3 / 1.1 / 3.2.

The user approved making `:all` the gaussian default if the coordinator recommends it. The
coordinator recommends it only after two checks:

1. **Strong-IV data,** where the gaussian sampler mixes well without the move. The move's ×2.4 cost
   could then lose on ESS per second.
2. **A long Geweke run of gaussian `:all`.** So far there is only in-suite 10k / 20k for gaussian
   `:cluster :all`, and a long run of gaussian `:outcome`.

## A. Mixing on strong-IV hedonic data

**Data:**
- `generate_hedonic_data(n, s)` with the default `gamma = [-1, 1, 1]` (the "base" DGP of 4g),
  for s = 1–20.
- Two families: **n = 500** and **n = 2000**. The second checks whether the cost/benefit shifts
  with n.

**Model and arms:**
- `model = "gaussian"`, `setup_default_priors(raw; J = 1)`, `sigma_scale = :hier`.
- Arms `:none`, `:outcome`, `:all`, with `collapsed_steps = 1` and `collapsed_adapt = 1000`.
- 4 chains × M = 6000, thin 3, the first 25% of saved draws dropped, `effects(...; n_g0 = 5)`.

**Harness:** `bench/phase6e_z03.jl`, generalized with keys that keep its defaults (the z03 run):
- `gamma=` (comma list, default `-1,1,0.3`);
- `n=` (default 500);
- `models=` (default `marginal,gaussian`).

Everything else is unchanged: the seeds, the task unit, the compile run, one write per task, and
the burn-in guard. Output goes to `bench/phase6f_base_n500*.csv` and `bench/phase6f_base_n2000*.csv`.

**Summary:** `bench/phase6f_summary.jl`, written before the run.
- It reads the two new families, plus the z03 gaussian rows from 6e.
- The same statistics as `bench/phase6e_z03_summary.jl`.
- A completeness check: s = 1–20, all arms, M = 6000, thin 3.

**Pre-stated rule:** recommend `:all` as the gaussian default if, in **each** of the three
families (z03 n500, base n500, base n2000):
1. the median paired ESS-per-second ratio `:all`/`:none` is ≥ 1.0 on each of PATE, PATT and PATU;
2. `:all` does not have ≥ 3 more datasets with R-hat > 1.1 than `:none`.

**Otherwise:**
- keep `:none`, and report;
- if `:outcome` passes where `:all` fails, report that as an option for the user. It is not
  adopted.

ESS per second uses the within-task `dpm!` time. Arms run back to back on the same core.

## B. Long Geweke: gaussian `:all`

- `bench/geweke.jl`, gaussian, `:all`, 500k draws, seed 1, with `CM_HIERR=1` (the `sigma_scale =
  :hier` default).
- Recorded in `bench/geweke_4g_long.md`.
- **Pass rule:** max |z| < 3.5 passes; 3.5–4.5 means rerun seeds 2 and 3, which must both be
  < 3.5; > 4.5 fails.

## C. If both pass: the default change (after the user sees the result)

The user's approval was conditional on the coordinator's recommendation, so a pass under the rules
above is enough to implement.

- **`src/gibbsinput.jl`:** `collapsed_move = (model in ("marginal", "gaussian") ? :all : :none)`.
- **Comments:** extend the 6e comments. The warnings already cover any model with the move on.
  Check that they fire for gaussian; 6e tested that they are silent for gaussian with the move
  off.
- **Tests:**
  - update the default assertions;
  - tests that relied on the gaussian default being off get an explicit `:none` or are adjusted,
    each listed;
  - the gaussian no-intercept case gets a clear error (check where the gaussian sampler reaches
    `collapsed_intercepts`).
- **Bench:** bench scripts that run the gaussian model with the default and record results are
  pinned to `:none`, using the 6e rule (fully pinned scripts only).
  - `bench/coverage.jl` runs only marginal: check this.
  - grep for `model="gaussian"` / `model = "gaussian"`.
- **Docs:** README, `docs/implementation_plan.md`, the handoff.
- **Gate:** the full test suite; an independent review of the diff.

## Cost

- A: 2 × 20 datasets × 12 gaussian chains. n = 500 takes about 17 s per dataset, n = 2000 about
  4× that. So under 5 min on 8 processes.
- B: about 25 min, on one process.

## Not in scope

- Gaussian-model coverage. The gaussian model is the k = 1 benchmark, and the move doesn't change
  the posterior: Geweke covers validity.
- Any marginal change.

## Plan critique (2026-12-04), as adopted (supersedes the text above where they differ)

**Families** (20 datasets each, gaussian model only, arms `:none`, `:outcome`, `:all`):

| Family | Data | Role |
|---|---|---|
| z03 | 6e part A, gaussian rows (reused) | the weak-IV case that raised the question; within-task ratios are valid; adds no new evidence |
| base | `generate_hedonic_data(500, s)`, γ_Z = 1 | moderate IV; `:none` ATE ESS 10.5/1000 (`bench/phase4f_mixing_base.md`) |
| z3 | `generate_hedonic_data(500, s; gamma = [-1, 1, 3])` | **the strong-IV case** (`bench/phase4f_mixing_z3.md`) |
| sim500 | `simulate_selection(500; scenario = :gaussian, rng)` (defaults: r2 = 0.7, iv = 1, realistic) | what gaussian users run: 5 covariates, the recommended generator |
| sim2000 | the same at n = 2000 | size |

- `simulate_selection` data come from `rng = Xoshiro(Int(hash((:sim, n, s, 20261204)) % typemax(Int32)))`.
- Truths are taken from `s.truth.sample`.
- The harness gets a `dgp=` key (`hedonic`, `sim`) along with `gamma=`, `n=` and `models=`.

**Rule:**
- Per dataset, compute r = (min-estimand ESS ratio `:all`/`:none`) ÷ (time ratio `:all`/`:none`).
  The min-estimand ESS is min(PATE, PATT, PATU) per arm, i.e. the bottleneck.
- Take the median of r over the 20 datasets in each **new** family (base, z3, sim500, sim2000),
  with a bootstrap 90% CI (10,000 resamples, `Xoshiro(20261204)`).
- **Recommend `:all`** if every new family's median r is ≥ 1.0.
- **Report to the user, with no automatic decision,** if any family's median is in [0.85, 1.0) and
  none is below 0.85.
- **Keep `:none` and report** if any family's median is < 0.85.
- z03 is reported but not ruled on.
- Also reported: per-estimand ratios, the R-hat > 1.1 counts per arm, and the `:outcome` figures
  (an option to mention, not to adopt).
- The trade-off is stated: a possible loss on easy data against R-hat failures going from 16 to 1
  on hard data.

**Geweke** (fixed proposal; the harness uses `collapsed_adapt = 0`):
- 500k: `OPENBLAS_NUM_THREADS=1 CM_HIERR=1 CM_CONFIGS=gaussian:cluster:all julia --project=. bench/geweke.jl`.
- 200k each: with `CM_R3=1`, with `CM_RIDGE=1` (the ridge block followed by the move, untested), and
  with `CM_COLLAPSED_STEPS=20` (the only setting with power for the latent redraw; `:all` moves a_d).
- Pass rule as in 6e.
- In-suite: gaussian `:all` with `hr = true`.

**Part C additions** (only if the rule recommends `:all`):
- `test/test_samplers.jl:14,21` (`@test_nowarn`, M = 5): pin `:none`.
- `test_collapsed_move.jl`: the gaussian default assertions and the "no warnings" case get an
  explicit `:none`. Add gaussian-default cases for both warnings and for the no-intercept error.
- `src/dpm_init.jl:212`: the error message names the default for gaussian too.
- `test_auto_scale.jl`: already pinned to `:fixed` / `:none` (d9ebcbe).
- Comments: `gibbsinput.jl:70–72`, `collapsed_move.jl:3`, `effects.jl:146` and the README.
- **A user-facing break to flag to the user before implementing.** The gaussian sampler accepted
  formulas without an intercept (`0 + x`). With a `:all` default these would error, saying to pass
  `collapsed_move = :none`. The marginal model already required intercepts; the gaussian model did
  not.
- Bench: nothing needs pinning, per the critique's grep.

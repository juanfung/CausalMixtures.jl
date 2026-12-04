# Phase 6e brief: `collapsed_move = :all` as the marginal default, and the z03 multi-seed check

*2026-12-03. Draft for the plan critique (phase gate step 0).*

## Decision already made (by the user, after Phase 6d)

- The default becomes `collapsed_move = :all` for `model = "marginal"`.
- The gaussian model stays at `:none`. It has validity checks for the move but no mixing evidence.
- `sd_intercept_d` stays 0.5.

**Correction carried in from 6d:** the one weak-IV hedonic run where `:outcome` beat `:all` (PATT
ESS 24.1 vs 11.5 per 1000) used `model = "marginal"` (`bench/phase4g_smoke.jl`). So part A bears on
the marginal default itself.

## A. The z03 multi-seed check (run first; about 20 min)

**Question:** on weak-instrument hedonic data, how does `:all` compare with `:outcome` and
`:none` across datasets? Was the single-dataset gap typical?

**Data:** `generate_hedonic_data(500, s; gamma = [-1.0, 1.0, 0.3])`, for s = 1–20. This is the z03
DGP of `bench/phase4f_mixing.jl` and `bench/phase4g_smoke.jl`. That DGP is unimodal (one Gaussian
component) with a weak instrument.

**Models and arms:**
- **Primary:** `model = "marginal"`, `slopes = :common`, `hierarchical = true`,
  `sigma_scale = :hier`, `setup_default_priors(raw)`. Arms `:none`, `:outcome`, `:all`, with
  `collapsed_steps = 1` and `collapsed_adapt = 1000`.
- **Secondary, report only:** `model = "gaussian"` with `setup_default_priors(raw; J = 1)` and the
  same three arms.

**Run:**
- 4 chains × M = 6000, thin 3, the first 25% of saved draws dropped, `effects(...; n_g0 = 5)`.
- Per chain, one `crng = Xoshiro(Int(hash((s, c, 20261203)) % typemax(Int32)))`, used by `dpm_init`,
  `dpm!` and `effects` in that order.
- The same chain seeds in every arm, so arm contrasts are paired.
- K = 8 single-threaded shards, resumable, one write per task.

**Harness:** `bench/phase6e_z03.jl`, launcher `bench/phase6e_z03_run.sh`, summary
`bench/phase6e_z03_summary.jl`.
- One row per (s, model, arm, estimand) with: mean, 2.5% and 97.5% quantiles, R-hat, ESS bulk,
  sample truth, seconds, acceptance and λ.
- The summary script is written **before the run**, and reviewed together with the harness.

**Outcomes:**
- Paired ESS-bulk ratios over the 20 datasets: median and bootstrap 90% CI, per estimand. The
  ratios are `:all`/`:none`, `:outcome`/`:none` and `:all`/`:outcome`.
- The same as ESS per second.
- The count of datasets with R-hat > 1.1 (PATE or PATU), per arm.
- Agreement: the median over datasets of |mean difference| / posterior sd, `:all` vs `:none`.

**Pre-stated reading (marginal):**
1. **Proceed with the approved `:all` default** if the median `:all`/`:none` ESS ratio is ≥ 1.5 for
   each of PATE, PATT and PATU.
2. **If `:outcome` is clearly better** (median `:all`/`:outcome` ratio < 0.8 on some estimand, with
   the CI's upper bound < 1): record it, and add a doc note recommending `:outcome` for
   weak-instrument data. The default is still `:all`, which rests on 6d's mixture evidence and the
   user's decision.
3. **Stop and report to the user, implementing nothing** if (1) fails, or if `:all` has more
   R-hat > 1.1 datasets than `:none`.

The gaussian model is reported only; no default change is proposed from it.

## B. The default change (after A passes)

1. **`src/gibbsinput.jl`:** set the keyword default
   `collapsed_move = (model == "marginal" ? :all : :none)`.
   - The positional pre-4g constructor keeps `:none`; it is documented as the old behaviour.
   - Update the comments that say "off by default": `src/gibbsinput.jl:57–71`,
     `src/dpm_marginal.jl:28`, and `src/collapsed_move.jl:2`.
2. **A missing intercept.** The move needs an intercept in both formulas, so marginal
   `slopes = :cluster`, `hierarchical = false` with no intercept would now throw from a default.
   - Proposal: keep the throw, with a clearer message that names the default and says to pass
     `collapsed_move = :none`.
   - Alternative for the critic to weigh: a sentinel default `:auto`, resolved in `dpm_init` to
     `:all` or `:none`.
   - (`:common` or `hierarchical = true` already require both intercepts: `src/dpm_marginal.jl:95`.)
3. **Adaptation and short runs.** The proposal adapts during sweeps 1–`collapsed_adapt` (1000), so
   draws from those sweeps are not from a fixed Markov kernel. `InputParams`' default M is 100.
   - Proposal: one warning per `dpm_init` when the move is on and `M < collapsed_adapt`, saying
     that the first `collapsed_adapt` sweeps must be discarded as burn-in. It would be emitted
     even if `verbose = false`? To be decided by the critic.
   - Document the burn-in requirement in the `InputParams` comment and in the README.
4. **Reproducibility of recorded runs.** These bench scripts use the marginal default and would now
   run with the move on: `bench/coverage.jl`, `bench/phase4b_mixing.jl`, `bench/phase4d_compare.jl`,
   `bench/phase6a_prime_ar.jl` and `bench/phase6c.jl`.
   - Pin `collapsed_move = :none` explicitly in each, so their recorded results stay
     reproducible.
   - In `bench/coverage.jl`, use a `move=` key, default `none`, so later tiers can choose.
   - Check: `bench/phase6d_check.jl` still reproduces tier 1 bit for bit, from a rerun of arm C reps
     1–3 of one cell with the pinned `coverage.jl`. Or check `coverage.jl` directly on one tier-1
     task.
5. **Tests** (`test/test_collapsed_move.jl`):
   - Update the default test: marginal → `:all`; gaussian, dpm, blocked and fmn → `:none`.
   - Add: a marginal run with defaults that has the move on (`collapsed_acceptance(st).prop > 0`
     after adaptation).
   - Add: the no-intercept marginal case gives the documented behaviour.
   - Add: the short-run warning.
   - Any existing test that relied on the marginal default being off gets `collapsed_move = :none`
     made explicit, or is updated, case by case. Each one is listed in the report.
6. **Validity coverage of the new default configurations.** Long Geweke has run marginal
   `:common :outcome`, `:cluster :outcome`, `:common :all` and gaussian `:outcome`.
   - Add a long Geweke run of **marginal `:cluster :all`** (hierarchical), about 80 s of sweeps,
     with `bench/geweke.jl`, recorded in `bench/geweke_4g_long.md`.
   - In-suite Geweke (`test/test_geweke.jl`): switch the marginal configuration from `:outcome` to
     `:all`, so the default is what is tested. Keep gaussian `:cluster :all`.
7. **Docs:** `README.md` (sampler options), `docs/implementation_plan.md` (4g row) and the
   handoff (a 6e row).

**Verification before commit:**
- The full test suite passes; report the count against 2,569.
- The new Geweke run passes (max |z| < 3.5 at 500k, as in 4g).
- An independent fresh-context review of the diff against this brief.

## Not in scope

- Any `sd_intercept_d` change.
- A `:all` default for the gaussian model.
- Mixture n = 2000 mixing (the next candidate phase).
- `collapsed_steps` or `collapsed_adapt` tuning.

## Stop-and-report triggers

- Part A's reading (3).
- A Geweke failure.
- Any test failure that is not explained by the default change itself.
- A tier-1 bit-for-bit mismatch with the pinned `coverage.jl`.

## Plan critique (2026-12-03), as adopted (supersedes the text above where they differ)

**Part A**
- **Task unit:** one dataset s. Inside it, loop over chains c = 1–4, and within each chain run all
  six (model, arm) runs back to back. This keeps arm timings on the same core. One compile run per
  process comes first.
- **ESS per second:** a within-task ratio, descriptive only. The M2 has 4 performance and
  4 efficiency cores.
- **Stop rule (3):** `:all` has at least 3 more R-hat > 1.1 datasets than `:none`. A single dataset
  is noise at about 36 ESS.
- **Bootstrap:** 10,000 resamples, `Xoshiro(20261203)`.
- **Acceptance and λ:** the mean over chains.
- **Agreement metric:** descriptive.
- **Seeds:** every row records its chain seeds.
- **Pilot:** the gaussian model's timing is piloted in the smoke test.

**Part B**
- **Adaptation is a correctness requirement.**
  - Every 10th adaptive sweep updates `Cinv` from the Hessian at the current θ before proposing
    (`src/collapsed_move.jl:196–205`). So adaptive sweeps are not π-invariant, and they must be
    discarded.
  - **Safeguards**, which warn even with `verbose = false`, like `warn_separated`:
    - (a) `dpm!` warns when the move is on and the cumulative sweep count after the batch is
      ≤ `collapsed_adapt`, meaning no post-adaptation draws exist.
    - (b) `effects` warns when the move is on and `burn * out.thin < collapsed_adapt`.
  - No warning in `dpm_init`.
  - The README example gets `burn` ≥ `collapsed_adapt` sweeps, and M large enough to keep draws.
- **Tests to fix:**
  - `test_collapsed_move.jl:276–289`: add `collapsed_move = :none` explicitly.
  - `test_phase1_fixes.jl:319, 321`: exact `@test_logs`. Check them against (a) and (b).
  - `test/integration/test_hedonic_model.jl:16–19`: burn must be ≥ 1000 sweeps.
  - Marginal `effects(...; burn = 0)` calls: pin `:none`, or accept the warning, case by case.
  - The new default test uses `collapsed_adapt = 20` and M = 30.
- **Bench pinning:**
  - Pin `collapsed_move = :none` only in the scripts whose other settings are fully pinned:
    `bench/coverage.jl` (via `move=`, default `none`; with a move, burn is forced to
    ≥ `cld(collapsed_adapt, thin)` saved draws), `bench/phase6a_prime_ar.jl` and `bench/phase6c.jl`.
  - The older phase-4/5 scripts were already not reproducible after 6b's `sigma_scale` default.
    They get no change; README/docs note that pre-6e bench runs used the move off.
  - **Check:** run the pinned `coverage.jl` on one tier-1 cell, reps 1–2, and diff its non-timing
    columns against `coverage_tier1_*.csv`.
- **Missing intercept:** keep the throw. `InputParams` is stored by reference, so `:auto` would
  mutate or go stale.
  - The clearer message goes in `dpm_init.jl` around line 211.
  - Document that setting `p.model` after construction doesn't recompute the default, as with
    `sigma_scale`.
- **Geweke:**
  - The long run of marginal `:cluster :all` uses `CM_HIERR=1`.
  - Add 200k runs of marginal `:cluster :all` with `hierarchical = false`, with `ridge_block`, and
    with `R3` (`sigma23_step`).
  - In-suite: marginal `:common :all` with `HIERR[] = true`.
  - **Pass rule, stated up front:** max |z| < 3.5 passes; 3.5–4.5 means rerun seeds 2 and 3, which
    must both be < 3.5; > 4.5 fails.
  - `label_step = :augmented` cannot be toggled in the harness; it is noted as unvalidated with the
    move.

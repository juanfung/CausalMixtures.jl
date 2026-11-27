# Phase 6c brief: diagnose the mixture PATT under-coverage at n = 500

*Coordinator brief, 2026-11-27. Self-contained.*

## Background

Repo: `/Users/jandk/Documents/jff/CausalMixtures.jl`, branch `sampler-rewrite`. Julia 1.12, run with
`julia --project=.`. Python only via `uv run` (never bare `python`). Do **not** push. Don't change any
file under `src/` (this phase is diagnosis only; if you find a real bug in `src/`, stop and report it).

The package fits a Dirichlet-process mixture of trivariate Gaussian selection models
(`model = "marginal"`, Design A, `slopes = :common`): per unit, z_i = (d*_i, y1_i, y0_i) with cluster
intercepts a_j = (a_dj, a_1j, a_0j), shared slopes b, cluster Σ_j with σ11 = 1. Defaults: hierarchical
intercepts a_j ~ N(m, diag(τ²)) (`hierarchical = true`) with m ~ N(0, V_m), τ²_l ~ IG(3, 2 s_l²), where
V_m and s² are read from the prior's intercept variances (`src/dpm_marginal.jl` ~lines 115–135); and the
learned Σ scale `sigma_scale = :hier` (as of Task 0, the default for `marginal`).

Tier 1 coverage (`bench/phase6b.md`, `bench/coverage_tier1_summary.md`): on `simulate_selection(...;
scenario = :mixture, diagnostic = true, iv = 1)` at **n = 500**, PATT under-covers under both priors:
coverage 0.72 / 0.83 at r2 = 0.5 and 0.85 (`:hier`) at r2 = 0.95, bias ≈ −0.2 (−0.16 at r2 = 0.95);
at n = 2000 the bias shrinks to ≈ −0.06. PATT R-hat is fine (≤ 6% of reps > 1.1 at r2 = 0.5), so it is
the posterior, not mixing.

### The DGP (read `src/simulate_selection.jl`, `_ss_params` and `_ss_draw`)

Diagnostic mixture: 3 types, shares (0.3, 0.4, 0.3), q = (−2, 0, 2), f = 10:
- y0 type mean μ0_t = 12 + 0.6 q_t (10.8, 12.0, 13.2): types are **well separated in y0**;
- y1 type mean μ1_t = μ0_t + 0.5 − 0.6 (q_t − 0) = 12.5 for every type: **y1 carries no type
  information** except through the per-type error scale (0.8, 1.0, 1.2) and per-type corr(v, u1);
- gain by type ≈ 1.7, 0.5, −0.7; selection intercept g0_t = −0.3 − 0.5 q_t (0.7, −0.3, −1.3), so the
  treated are dominated by type 1 (big gain), and PATT is well above PATE.

So a treated unit's type, hence its counterfactual y0, is identified mostly through the selection
model (cluster propensities), not through its own y1. That suggests a fourth hypothesis.

## Hypotheses

- **H1** the hierarchical intercepts shrink type-specific intercepts (in particular a_0 of the
  mostly-treated type) toward the common mean m;
- **H2** the β^c (intercept) prior, and the slope priors, are too tight;
- **H3** a small treated type is merged with another type;
- **H4** (coordinator's addition) treated units are mis-assigned across types because y1 is
  type-uninformative: their posterior "counterfactual donors" (the controls they co-cluster with) are
  a mix of types, pulling the imputed y0 of type-1 treated units up and PATT down. This is a
  finite-sample identification effect that should fade with n.

## What to build

1. `bench/phase6c.jl`, modelled on `bench/coverage.jl` (resumable CSV output, process shards
   `shard=i/K`, single-threaded processes). Differences:
   - **Common random numbers.** Per (r2, rep), simulate the data **once** with a seed that depends on
     (scenario, n, r2, diagnostic, rep, seed0) but **not on the arm**, and fit every arm on the same
     data with the same chain seeds. One task = one (r2, rep, arm).
   - **Cells:** scenario `:mixture`, `diagnostic = true`, n = 500, iv = 1, r2 ∈ {0.5, 0.95}.
   - **Arms** (all `model = "marginal"`, `slopes = :common`, `sigma_scale = :hier`, set explicitly):
     - `H`: `hierarchical = true` (the default; replicates tier 1's `:hier` cell, new seeds);
     - `N`: `hierarchical = false`;
     - `HW`: `hierarchical = true`, coefficient priors widened 2× in sd:
       `setup_default_priors(raw; sd_intercept = 2.0, sd_intercept_d = 1.0, sd_probit = 1.0, sd_outcome = 2.0)`
       (check in `src/dpm_marginal.jl` that V_m and τ²'s scale follow the widened intercept variances
       and say so in the report);
     - `NW`: `hierarchical = false` with the same widened priors.
   - **Run settings as tier 1:** 4 chains × M = 6000, thin so 2000 draws are saved per chain, discard the
     first 25%, `effects(...; n_g0 = 5)`. Also `latent_thin` so about 200 latent/label draws per chain are
     saved (enough for the diagnostics below; watch memory).
   - **Per task, record** (one row per estimand for the coverage block, plus one wide row of diagnostics
     per task, or a second CSV; your choice, document it):
     - PATE / PATT / PATU: mean, 95% interval, width, population and sample truth, coverage, bias,
       R-hat, bulk ESS (same as `bench/coverage.jl`); SATT and SATU posterior mean and interval
       against the sample truth;
     - mean k, k(≥5%), separated share, posterior means of r and of τ² and m (when hierarchical);
     - **partition recovery** (pooled labels over the 4 chains after burn-in; `partition_summary` works
       per `GibbsOut`, so either pool labels yourself or average the per-chain PSMs, and say which):
       adjusted Rand index of the point partition vs the true types; the point partition's
       contingency table vs true type, flattened, separately for treated and controls; number of
       point-partition clusters with ≥ 5% of units;
     - **co-clustering by true type:** mean PSM within same true type vs across types, split into
       treated–treated, control–control and treated–control pairs;
     - **counterfactual-donor purity (H4):** for each treated unit i of true type t,
       purity_i = Σ_{j control, type t} PSM_ij / Σ_{j control} PSM_ij; report the mean by true type t
       (and the same for controls with treated donors);
     - **bias decomposition of SATT by true type:** from the saved latent draws (`out.out_data`, the
       imputed y_miss; check its scale and use the same unscaling as `effects()` for `satt`), for treated
       units of each true type t: share of treated, mean imputed y0 minus true y0 (from
       `s.potential.y0`), on the original y scale. The type contributions should add up to SATT's
       bias vs the sample ATT (check this identity in the script with an assertion or a printed check).
     - seconds per task.
   - Fixed `seed0`, documented. Results deterministic given (r2, rep, arm).
2. `bench/phase6c_run.sh`: launcher like `bench/phase6b_run.sh` (K = 8 processes, `OPENBLAS_NUM_THREADS=1`,
   logs in `bench/logs/`, resumable). 50 reps per (r2, arm): 400 tasks.
3. `bench/phase6c_summary.jl`: per (r2, arm) table: coverage (pop) with MC se, width, bias, RMSE,
   share R-hat > 1.1 for PATE/PATT/PATU; SATT bias; k, k5, sep; ARI; within/across co-clustering;
   donor purity by type; SATT bias decomposition by type. **Paired** comparisons on the common data:
   mean PATT bias difference between arms (N − H, HW − H, NW − H) with paired se. Output Markdown.

## Pilot (do this; do NOT launch the full run)

Run 2 reps × 2 r2 × 4 arms (16 tasks) with K = 8 shards into a pilot output file (e.g.
`bench/phase6c_pilot*.csv`), then run the summary on it. Report the seconds per task under 8-way
concurrency and the projected wall time of the full 400-task run. The coordinator launches the full
run.

## Checks before you report

- One task's numbers sanity-checked by hand: the PATT truth matches tier 1's population PATT for this
  cell (see `bench/coverage_tier1_n500.shard*.csv`); the SATT bias decomposition sums to the SATT bias.
- The `H` arm uses exactly the settings of tier 1's `:hier` cell except seeds and `latent_thin`.
- `julia --project=. -e 'using Pkg; Pkg.test()'` is **not** required (no `src/` changes), but do not
  break anything.

## Deliverables and report

Commit the three scripts and the pilot output (one or two small commits, message ending with the
attribution line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`). Report: files, design
decisions (pooling, CSV layout), the pilot table, timing and projected wall time, and anything in the
code that contradicts this brief (stop and report rather than improvise).

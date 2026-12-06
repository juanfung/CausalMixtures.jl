# CausalMixtures.jl

Bayesian nonparametric causal inference using Dirichlet Process Mixtures,
inspired by:

Li, M., Poirier, D.J. and Tobias, J.L. (2004), Do dropouts suffer from dropping
out? Estimation and prediction of outcome gains in generalized selection models.
J. Appl. Econ., 19: 203-225. https://doi.org/10.1002/jae.731

## Quick Reference - Working Workflow

### 1. Generate/Prepare Data
```julia
using CausalMixtures, Random

# Option A: Use simulation utility (for testing)
data = CausalMixtures.generate_hedonic_data(500, 1234)  # n=500, seed=1234

# Option B: Real data - needs DataFrame with:
# - Y_obs: continuous outcome
# - D_obs: binary treatment (0/1) 
# - X, Z: covariates/instruments
```

### 2. Set Up Model
```julia
# Define formulas
formula_y = @formula(Y_obs ~ X)        # Outcome equation
formula_d = @formula(D_obs ~ Z + X)    # Selection equation

# Create data object
raw_data = RawData(formula_y, formula_d, data.df)

# Set up priors: the calibrated defaults (docs/priors.md), on the standardized scale,
# so run with scale_data=(true,true). Intercept columns are found by name.
priors = setup_default_priors(raw_data)
# equivalently setup_default_priors(kx, kz) with kx = 2 outcome and kz = 3 selection columns
```

### 3. Run Sampler
```julia
# Configure sampler - USE THESE RELIABLE OPTIONS:
params = InputParams(
    M=3000,                    # MCMC iterations
    scale_data=(true,true),    # Scale data
    verbose=true,              # Show progress
    model="blocked",           # ✅ RELIABLE (or "dpm")
    # model="marginal"         # Design A (Phase 4a, in validation); slopes=:common or :cluster;
    #                          # learns the Sigma scale by default (sigma_scale=:hier; :fixed for C3 as given);
    #                          # runs the collapsed move by default (collapsed_move=:all), whose first
    #                          # collapsed_adapt=1000 sweeps adapt and must be discarded (burn below)
    # model="gaussian"         # the k = 1 benchmark; the same sigma_scale and collapsed_move defaults
    thin=1,                    # save (theta_j, n_j, alpha) every thin-th iteration
    latent_thin=0              # save latent data and labels every k-th iteration (0 = never)
)

# Initialize and run, with an explicit random number generator (default: the global RNG)
rng = Xoshiro(2026)
init = dpm_init(raw_data, priors, params; rng=rng)
state, input, output = dpm!(init...; rng=rng)
```

### 4. Calculate Treatment Effects
```julia
# Per-draw, label-invariant average effects on the original y scale (discard burn-in draws:
# burn counts saved draws, so burn * thin sweeps; with model="marginal" or "gaussian" it must
# cover the collapsed move's 1000 adaptive sweeps, and effects warns if it does not)
eff = effects(output, input; rng=rng, burn=1000)
s = effects_summary(eff)          # or effects_summary([eff1, eff2, ...]) over several chains

# Posterior mean and 95% credible interval of the population ATE, ATT and ATU
for (name, v) in pairs(s)
    v === nothing && continue      # satt/satu need saved latent draws (latent_thin > 0)
    println("$(name): $(round(v.mean, digits=3))  95% CI $(round.(v.q[[1, 3]], digits=3))")
end
```

`effects` returns, per saved draw, PATE (the average of x'(β1 − β0) over the sample's
covariates), PATT and PATU (the closed-form TT and TUT averaged over the treated and untreated
units' own covariates), and, when latent draws are saved, the sample SATT and SATU. Their
quantiles are **credible intervals** for these averages.

The older `rand_ppd` + `dpm_ate` route gives something different: draws from the **predictive
distribution of one new unit's gain** y1 − y0 at chosen covariates. Its spread includes that unit's
own errors and depends on σ23, which the data do not identify, so its quantiles are predictive
intervals for an individual, not confidence or credible intervals for the ATE:
```julia
xbar, wbar = mean_covariates(input)
gains = dpm_ate(rand_ppd(rng, output, input, xbar, wbar), input)   # one new unit's gain
```

Partition summaries (with `latent_thin > 0`): `partition_summary(output; burn)` gives the posterior
similarity matrix, a point partition (minimum expected Binder loss), the posterior of k and the
separated-units share.

## Key Functions Reference

| Function | Purpose | Notes |
|----------|---------|-------|
| `generate_hedonic_data(n, seed)` | Simulate test data | Returns data object with true effects |
| `setup_default_priors(raw_data)` | Default priors (C3, standardized scale; `marginal` and `gaussian` learn the Σ scale r by default) | or `setup_default_priors(kx, kz)`; the old `setup_default_priors(ktot)` is deprecated |
| `dpm_init()` | Initialize sampler | Returns (state, input, output) |
| `dpm!()` | Run MCMC sampler | Main sampling function |
| `effects()` | Per-draw PATE, PATT, PATU (and SATT, SATU) | Original y scale; `effects_summary()` for credible intervals |
| `partition_summary()` | Similarity matrix, point partition, posterior of k | Needs `latent_thin > 0` |
| `rand_ppd()` | Predictive draws of a new unit's (d*, y1, y0) | Size: (3 × M) matrix |
| `dpm_ate()` | A new unit's predictive gain y1 − y0 | Predictive intervals (depend on σ23), not ATE credible intervals |

## Sampler Status

| Sampler | Status | When to Use |
|---------|--------|-------------|
| `"blocked"` | ✅ **Reliable** | Default choice, stable |
| `"dpm"` | ✅ **Reliable** | More flexible, research use |
| `"marginal"` | 🧪 **In validation** | Design A (`docs/implementation_plan.md` §06): β integrated out of the label step; `slopes=:common` (default) or `:cluster`. Use `setup_default_priors(raw_data; slopes=:common)` |

**Marginal and gaussian sampler options** (`InputParams` keywords; `src/gibbsinput.jl` documents them all):
- `collapsed_move` (Phase 4g; default `:all` for `model="marginal"` since Phase 6e and for
  `model="gaussian"` since Phase 6f, `:none` for the other models, which do not implement it): per
  cluster, a Metropolis move of the intercepts and (σ12, σ13) with the latent data integrated out,
  then an exact redraw of the latent data. `:outcome` moves only the outcome intercepts; `:none`
  turns it off. **It needs an intercept in both formulas**: for a model without one (e.g.
  `@formula(Y_obs ~ 0 + X)`), `dpm_init` errors unless you pass `collapsed_move=:none`. This is a
  change for the gaussian model, which ran such formulas by default before Phase 6f.
- `collapsed_steps` (default 1) MH steps per cluster per sweep; `collapsed_adapt` (default 1000):
  the proposal adapts during the chain's first `collapsed_adapt` sweeps (counted over `dpm!`
  calls) and is then frozen. **The adaptive sweeps are not draws from the posterior**: run more
  than `collapsed_adapt` sweeps and discard them, e.g. `effects(...; burn)` with
  `burn * thin >= collapsed_adapt`. `dpm!` warns while a chain has not passed them, and `effects`
  warns when its `burn` does not cover them (both even with `verbose=false`).
- `burnin_hold` (Phase 7, F6; default `:auto` since Phase 7 stage 6): during the chain's first H
  sweeps (counted over `dpm!` calls) the marginal sampler holds the shared slopes and (m, τ²) at a
  one-cluster fit computed before sweep 1. `:auto` gives H = 500 for `model="marginal"`,
  `slopes=:common`, `hierarchical=true`, and 0 (no hold) for everything else; an integer H ≥ 0
  sets it explicitly (0 = off). An explicit H > 0 is only for that scope (`ArgumentError`
  otherwise). The positional `InputParams(...)` constructors give 0. `CausalMixtures.hold_sweeps(params)` returns
  the resolved H. Evidence: `bench/phase7_confirm.md` (at mixture n = 2000 it removes almost all
  trapped chains: reps with a trapped chain 14 → 0 of 100).
  - **The held sweeps are burn-in only**: discard them like the adaptive sweeps (`dpm!` and
    `effects` warn, with the threshold max(`collapsed_adapt`, H); the messages print the resolved
    value, e.g. `burnin_hold = :auto (500)`). Under the defaults `collapsed_adapt = 1000` > 500, so
    the burn-in requirement is unchanged; a chain of M ≤ 500 sweeps is held throughout (and warned).
  - The fit is computed only on a chain's first `dpm!` call (no sweeps run yet). A chain whose hold
    is set after it started, or whose first call used `test=true`, gets no fit: its remaining held
    sweeps hold the current values, which may be a trapped state (valid, but useless).
    `dpm!(...; test=true)` runs without the hold. See `src/dpm_marginal.jl`.
  - **Cost:** about 1–2% of a 6000-sweep chain (`bench/phase7_timing_summary.md`).
  - **Run length at n ≈ 2000:** the hold removes trapped chains but not the slow partition mixing.
    Run about 2× the sweeps (e.g. M = 12000, thin 6, burn the first 25%) and check R-hat. In Phase
    7 that left 4 of the 28 reps the hold alone left at R-hat > 1.1 still above it
    (`bench/phase7_fl_summary.md`). Evidenced for the mixture n = 2000 simulation cells with 4
    chains only.
- The model-dependent defaults (`collapsed_move`, `sigma_scale`) are set by the keyword
  constructor; changing `params.model` afterwards does not recompute them. **`burnin_hold = :auto`
  is the exception**: it is resolved each time it is read, so it follows a later change of
  `model`, `slopes` or `hierarchical` (and never throws for it). For example,
  `p = InputParams(model="dpm"); p.model = "marginal"` gets the hold (500 sweeps) but not the
  collapsed move (`p.collapsed_move` stays `:none`).
- **Results change (Phase 7 stage 6):** every `marginal` chain with `slopes=:common` and
  `hierarchical=true` built with the keyword constructor now runs the hold by default, so its
  output for a given seed differs from earlier versions (the extra fit also takes one draw from the
  chain's RNG). Pass `burnin_hold=0` to reproduce them.
- **Saved objects from before Phase 7 (upgrade note):** Phase 7 added the field
  `InputParams.burnin_hold`, so a `GibbsInput` (and anything holding one) saved by an earlier
  version no longer loads as an `InputParams`: `Serialization.deserialize` fails (e.g. `EOFError`),
  and JLD2 (`dpm_dump!` / `dpm_load`) returns a reconstructed type at best. Such a chain cannot be
  continued; rebuild the input with `dpm_init` (same data, priors and params) and re-run it. Saved
  `GibbsOut` draws without the input are not affected. (Example: the Phase 7 stage-1 end states in
  `bench/logs/phase7_diag/states/*.jls`.) Stage 6 changed the field's type from `Int64` to
  `Union{Int64,Symbol}`: saves made by Phase 7 before stage 6 still load, with their integer value
  (checked with `Serialization` and JLD2 on Julia 1.12), but a save holding `burnin_hold = :auto`
  cannot be read by an earlier version.
- Bench runs recorded before Phase 6e (marginal) or 6f (gaussian) (`bench/`) used the move off,
  the default then. The scripts whose settings are fully pinned (`bench/coverage.jl`, via `move=none`,
  `bench/phase6a_prime_ar.jl`, `bench/phase6c.jl`) pin `collapsed_move=:none`; the older phase-4/5
  scripts do not, and no longer reproduce their records. Every bench script recorded before Phase 7
  stage 6 that builds marginal params pins `burnin_hold=0` (no hold, as recorded); `bench/phase7_confirm.jl` sets it per arm.

## Testing

```julia
# Run all tests
include("test/runtests.jl")

```

## File Structure
```
├── examples
│   └── hedonic_selection
├── git_push_all.sh
├── README.md
├── src
│   ├── CausalMixtures.jl
│   ├── dpm_blocked.jl
│   ├── dpm_fmn.jl
│   ├── dpm_gaussian.jl
│   ├── dpm_gibbs.jl
│   ├── dpm_init.jl            # Initialization functions
│   ├── dpm_marginal.jl        # Design A sampler (model = "marginal")
│   ├── dpm_ppd.jl             # rand_ppd(), dpm_ate()
│   ├── gibbsinput.jl
│   ├── gibbsout.jl
│   ├── gibbsppd.jl
│   ├── gibbsstate.jl
│   ├── misc_functions.jl
│   ├── sampler_functions.jl    # MCMC sampler helper functions
│   └── simulation_utils.jl     # generate_hedonic_data(), setup_default_priors()
└── test
    ├── integration
    │   └── test_hedonic_model.jl # integreation tests for working samplers
    ├── runtests.jl             # run suite of unit tests + integration tests
    ├── testCausalMixtures.jl
    ├── testdpm_init.jl
    ├── testgibbsinput.jl
    ├── testgibbsout.jl
    ├── testgibbsppd.jl
    └── testgibbsstate.jl
```

## Notes

- **Always use `"blocked"` sampler** unless you need `"dpm"` flexibility
- **ktot = length of parameter vector** (gamma + beta_1 + beta_0)
- **PPD matrix is (3 × M)**: [selection, treated outcome, control outcome]

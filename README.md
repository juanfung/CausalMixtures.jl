# CausalMixtures.jl

Bayesian estimation of treatment effects in a selection model with a binary treatment. A probit
equation selects units into treatment, each unit has two potential outcomes, and the intercepts
and the error covariance of the three equations follow a Dirichlet process mixture of normals.
The model follows Li, Poirier and Tobias (2004):

Li, M., Poirier, D.J. and Tobias, J.L. (2004), Do dropouts suffer from dropping out? Estimation
and prediction of outcome gains in generalized selection models. J. Appl. Econ., 19: 203-225.
https://doi.org/10.1002/jae.731

The model, the priors and the sampler are written up in
[docs/model_and_computation.md](docs/model_and_computation.md).

The package is not registered. Clone the repository, start Julia in it with
`julia --project=.`, and run `] instantiate` once. The examples below run as written in that
environment.

## Workflow

### Data and formulas

```julia
using CausalMixtures, StatsModels, Random

sim = simulate_selection(500; scenario = :mixture, rng = Xoshiro(1))
df = sim.df

formula_y = @formula(Y_obs ~ log_sqft + age + log_lot + bedrooms + income)
formula_d = @formula(D_obs ~ log_sqft + age + log_lot + bedrooms + income + distance)
raw = RawData(formula_y, formula_d, df)
```

`simulate_selection` draws house-price data with a known truth. With your own data, `df` is a
`DataFrame` with a continuous outcome, a 0/1 treatment and the covariates. The instrument
`distance` appears only in the selection formula; see [Formulas and instruments](#formulas-and-instruments).

### Priors and settings

```julia
priors = setup_default_priors(raw)

params = InputParams(
    model = "marginal",          # the recommended sampler (the default)
    scale_data = (true, true),   # standardize y and covariates, as the priors assume (the default)
    M = 6000,                    # sweeps per chain
    thin = 3,                    # save every 3rd sweep: 2000 saved draws
    latent_thin = 30,            # save labels and latent data every 30th sweep
    verbose = false,
)
```

`latent_thin > 0` is needed for SATT, SATU and `partition_summary`. Leave the other fields at
their defaults; they are listed under [Samplers and options](#samplers-and-options).

### Several chains

```julia
fits = map(1:4) do c
    rng = Xoshiro(100 + c)
    state, input, out = dpm!(dpm_init(raw, priors, params; rng = rng)...; rng = rng)
    (state = state, input = input, out = out, rng = rng)
end
```

Give each chain its own random number generator, and pass the same one to `dpm_init` and `dpm!`.
One chain takes about 10 seconds on a laptop.

### Burn-in and run length

```julia
burn = length(fits[1].out.out_dp) ÷ 4   # 500 saved draws, the first 1500 sweeps
```

`burn` counts saved draws, so it drops the first `burn * thin` sweeps. Under the defaults, drop
at least the first 1000 sweeps. The collapsed move tunes its proposal during sweeps 1–1000, and
the shared slopes are held at a one-cluster fit during sweeps 1–500. Neither window gives draws
from the posterior. `effects` warns when `burn` is too small.

Start with `M = 6000` at n ≈ 500, as the simulation studies did, and double it until the
estimands pass the checks under [Diagnostics](#diagnostics). At n ≈ 2000 the partition mixes more
slowly: start at about twice that (`M = 12000`, `thin = 6`, drop the first quarter;
`bench/phase7_fl_summary.md`). A sweep there costs about four times as much as at n = 500.

### Treatment effects

```julia
effs = [effects(f.out, f.input; rng = f.rng, burn = burn) for f in fits]
s = effects_summary(effs)

for (name, v) in pairs(s)
    v === nothing && continue      # satt and satu need latent_thin > 0
    lo, hi = round.(v.q[[1, 3]], digits = 3)
    println("$name: mean $(round(v.mean, digits = 3)), 95% interval ($lo, $hi), ",
            "R-hat $(round(v.rhat, digits = 3)), ESS $(round(Int, v.ess_bulk))")
end
sim.truth.population   # the simulation's pate, patt and patu
```

`effects` gives one value per kept draw, on the original y scale. `pate` averages x'(β1 − β0)
over the sample's covariates under the fitted mixture. `patt` and `patu` are the mixture's
effects on the treated and the untreated, averaged over those units' covariates. `satt` and
`satu` average y1 − y0 over the treated and the untreated units in the sample, with the
counterfactual imputed. `effects_summary` pools the chains; its quantiles are credible intervals.

Read the `pate`, `patt` and `patu` intervals as conditional on your sample's covariates. They leave
out how those covariates vary between samples. When the covariates explain most of the outcome and the
effect varies strongly with them, the PATT interval can be too narrow for the population PATT. In
simulations where they explained 95% of the outcome variance, the 95% interval covered the
population PATT in 77–91% of runs on Gaussian, skewed and selection-on-gains data
(`bench/coverage_tiers.md`, `bench/phase6b.md`, `bench/pop_target.md`).

If your question is about the population the units were drawn from, pass `target = :population`:

```julia
effs_pop = [effects(f.out, f.input; rng = f.rng, burn = burn, target = :population) for f in fits]
effects_summary(effs_pop).patt.q   # 2.5%, 50% and 97.5% quantiles
```

Each draw then weights the units at random (the Bayesian bootstrap, Rubin 1981), which adds the
sampling variation of the covariates to the `pate`, `patt` and `patu` intervals. `satt` and `satu`
do not change. Keep the default when the question is about the units you have. The option assumes
that the units were drawn independently from the population; it does not handle survey weights or
clustered samples.

In 180 simulated datasets of that kind, the `:population` interval covered the population PATT in
92% of runs, against 84% for the default (`bench/pop_target.md`). The PATT intervals were about 26%
wider. Mixture data and small samples have not been tested.

Check R-hat and ESS on the default target. The random weights differ from draw to draw, so under
`:population` R-hat is lower and the ESS higher although the chains mix no better.

### Diagnostics

```julia
using Statistics

outs = [f.out for f in fits]
d = chain_diagnostics(outs, fits[1].input; burn = burn)
println("k: R-hat $(round(d[:k].rhat, digits = 3)), mean $(round(d[:k].mean, digits = 2))")

sep = mean(mean(o.out_sep[(burn + 1):end]) for o in outs)
println("separated share: $(round(100sep, digits = 1))%")

ps = partition_summary(fits[1].out; burn = burn * params.thin ÷ params.latent_thin)
sort(collect(ps.k))   # posterior of the number of clusters, chain 1
```

R-hat is the rank-normalized split R-hat of Vehtari et al. (2021). An R-hat below 1.01 with a
bulk ESS of a few hundred is good. Above 1.1 the chains clearly disagree. Otherwise, or when the
ESS is low, continue every chain and set `burn` to a quarter of the saved draws again:

```julia
for f in fits
    dpm!(f.state, f.input, f.out; rng = f.rng)   # M more sweeps, appended to f.out
end
burn = length(fits[1].out.out_dp) ÷ 4
```

Then rerun `effects` and the checks. `chain_diagnostics` gives R-hat and ESS for the number of
clusters k and for α. The separated share is the share of units in clusters under 5% or over 95%
treated, where one of the two outcomes rests mostly on the prior; `dpm!` warns when it is above
5%.

### Saving, loading and continuing

```julia
file = joinpath(mktempdir(), "fits.jld2")
JLD2.jldsave(file; fits)

fits = JLD2.load(file, "fits")
f = fits[1]
state, input, out = dpm!(f.state, f.input, f.out; rng = f.rng)   # M more sweeps, appended to out
length(out.out_dp)
```

`using CausalMixtures` also loads `JLD2`. Calling `dpm!` on a chain that has run continues it and
appends to `out`, so `burn` still counts from the first sweep. A save may not load after the
package's types change; see [Upgrading](#upgrading).

`dpm_save` writes one chain's state, input and draws to a file of its own, and `dpm_load` reads
them back:

```julia
dir = mktempdir()
dpm_save(state, input, out; fname = "chain1", dir = dir)   # writes dir/chain1.jld2, runs no sweeps
state, input, out = dpm_load("chain1", dir)
```

A long chain can be run in batches, so that its draws need not all stay in memory.
`dpm_dump!(state, input, out; fname, dir, rng)` saves `out` with `dpm_save` and then runs `M`
more sweeps into a new output, which it returns. Each save adds a batch to the file under its sweep
range, such as `"out-6001:12000"`, and replaces the stored state and input. With several batches,
`dpm_load` returns them as a `Dict`, and `dpm_combine_outputs` joins them into one output in sweep
order. It stops with an error if a batch is missing in the middle or two batches overlap; leaving
out the first batches (the burn-in) is fine. Batches overlap when an output that `dpm!` has
appended to is saved again to the same file, so save such an output to a new file, or use
`dpm_dump!`.

## Formulas and instruments

The selection formula should contain at least one variable that is left out of the outcome
formula: an instrument that moves treatment but not the outcomes. Without one, the selection
covariances, and with them PATT and PATU, are identified only through the shape of the error
distribution, and a mixture makes that weak. Expect slow mixing and wide intervals, and the same
to a lesser degree with a weak instrument. In simulations with a median first-stage F of 6–24,
the 95% intervals still covered 97–100% of the time, but were about three times as wide as with a
strong instrument in an earlier study, and between a sixth and two thirds of the fits had a max
R-hat of 1.05 or more. Check R-hat and run longer if it is above 1.05.

Keep the intercept in both formulas. The defaults need it: the collapsed move, the shared slopes
and the hierarchical intercepts. To fit formulas without one, pass `collapsed_move = :none`,
`slopes = :cluster` and `hierarchical = false`, with priors from
`setup_default_priors(raw; slopes = :cluster)`; for `"gaussian"`, `collapsed_move = :none` is
enough.

## Predictions for one new unit

```julia
xbar, wbar = mean_covariates(f.input)
gains = dpm_ate(rand_ppd(f.rng, f.out, f.input, xbar, wbar; burn = burn), f.input)
quantile(gains.ate, [0.025, 0.5, 0.975])
```

`rand_ppd` draws the outcomes of one new unit at given covariates, and `dpm_ate` turns them into
that unit's gain y1 − y0 on the y scale. The covariates are on the sampler's scale, which is
standardized when `scale_data` is set; `mean_covariates` gives the average unit. The spread
includes the unit's own errors and depends on σ23, which the data do not identify. The quantiles
are predictive intervals for an individual, not intervals for an average effect. `burn` drops
the first `burn` saved draws, as in `effects`, and `rand_ppd` warns in the same cases.

## Warnings

| Warning (start of the message) | From | What it means | What to do |
|---|---|---|---|
| `burnin_hold = :auto (500): the chain has run m sweeps, all within its first 500 (burnin_hold) held sweeps` | `dpm!` | The chain has not yet left burn-in. | Call `dpm!` again to continue it, and drop the sweeps the message names. |
| `collapsed_move = :all: the chain has run m sweeps, all within the move's first 1000 (collapsed_adapt) adaptive sweeps` | `dpm!` | Same, for the move's adaptation. | Same. |
| `effects: collapsed_move = :all adapts its proposal during the chain's first 1000 sweeps ... but burn = b keeps saved draws from sweep s on` | `effects`; `rand_ppd` (the message starts `rand_ppd:`) | Some kept draws are burn-in. The message may name the hold too. | Use the `burn` it prints. |
| `burnin_hold = ... >= collapsed_adapt = ...: all of the collapsed move's proposal adaptation happens while the shared slopes and (m, tau2) are held` | `dpm_init` | The move tunes its proposal to the held state. The chain is valid. | Set `collapsed_adapt` above the hold length. |
| `x% of units sit, on average, in clusters that are under 5% or over 95% treated` | `dpm!` (marginal) | The separated share is above 5%. | PATT and PATU then lean on the prior. Say so when you report them, or use a stronger instrument. |
| `the priors were built for slopes = :common but the sampler runs slopes = :cluster` | `dpm_init` (marginal) | The prior's outcome-slope scale was set for the other slope mode. | Build the priors with `setup_default_priors(raw; slopes = :cluster)` (or the mode you run). |
| `Gaussian sampler requires J=1 (single component). Automatically setting J=1.` | `dpm_init` (gaussian) | Harmless: the one-component model resets J. | Pass `setup_default_priors(raw; J = 1)` to silence it. |
| `model = "fmn" holds alpha fixed at prior_dp.alpha` | `dpm_init` (fmn) | `fmn` has no α update, so the Gamma prior on α is not used. | Pass `setup_default_priors(raw; alpha_shape = 0)` to silence it. |
| `setup_default_priors(ktot) is deprecated` | `setup_default_priors` | The old diffuse prior. | Use `setup_default_priors(raw)`. |

Some settings stop with an `ArgumentError` instead. Formulas without an intercept need the
settings given under [Formulas and instruments](#formulas-and-instruments); for `"marginal"` the
error lists the ones still to change. An explicit `burnin_hold`
above 0 needs `model = "marginal"`, `slopes = :common` and `hierarchical = true`. The learned Σ
scale needs a diagonal R.

## Samplers and options

| `model` | Status |
|---|---|
| `"marginal"` | The recommended sampler: a collapsed Gibbs sampler (Neal's Algorithm 8) with the cluster coefficients integrated out of the label step. |
| `"gaussian"` | One normal component (k = 1). A benchmark. |
| `"blocked"` | Truncated stick-breaking with `J` components. A cross-check for effects; it mixes slowly over partitions, so do not use it for k. |
| `"dpm"` | The original Pólya-urn sampler, superseded by `"marginal"`. Its new-cluster step is biased (`docs/sampler_review.md`, bug 2). |
| `"fmn"` | Finite mixture with `J` components. Legacy. α stays fixed at `prior_dp.alpha`: the sampler has no α update, and `dpm_init` warns unless you pass `alpha_shape = 0`. |

The `InputParams` fields below apply to `"marginal"`; `sigma_scale`, `collapsed_move`,
`sigma23_step` and `ridge_block` also apply to `"gaussian"`. `src/gibbsinput.jl` documents each
one.

| Field | Default | What it does |
|---|---|---|
| `slopes` | `:common` | `:common` shares the covariate slopes across clusters; `:cluster` gives each cluster its own. |
| `hierarchical` | `true` | Cluster intercepts a_j ~ N(m, diag τ²), with m and τ² learned. |
| `sigma_scale` | `:hier` | Learns the scale r of the Σ prior. `:fixed` uses the prior's R as given. |
| `collapsed_move` | `:all` | A Metropolis move of each cluster's intercepts and (σ12, σ13) with the latent data integrated out. `:outcome` leaves out the selection intercept; `:none` turns it off. |
| `collapsed_adapt` | 1000 | Sweeps during which the move tunes its proposal. Burn-in. |
| `collapsed_steps` | 1 | Move steps per cluster per sweep. |
| `burnin_hold` | `:auto` | Holds the shared slopes and (m, τ²) at a one-cluster fit for the first 500 sweeps. Burn-in. `:auto` is 500 for `marginal` with `slopes = :common` and `hierarchical = true`, and 0 otherwise. |
| `label_step` | `:r2` | The joint label-and-latent step. `:augmented` scores labels on the current latent data. |
| `sigma23_step` | `false` | An extra slice-sampling step for σ23. |
| `ridge_block` | `false` | Replaces the Σ update with a joint draw of the outcome coefficients, (σ12, σ13) and Ω = Var(y1, y0 \| d*). |

Choose `slopes = :cluster` when you expect the covariate effects themselves, and so
x'(β1 − β0), to differ between latent groups. With `:common` the clusters differ only in their
intercepts and error covariances. `:cluster` has more parameters per cluster, runs without the
burn-in hold, and is not covered by the coverage studies. Build its priors with
`setup_default_priors(raw; slopes = :cluster)` and set `InputParams(slopes = :cluster)`.

## Functions

| Function | Purpose |
|---|---|
| `simulate_selection(n; scenario, rng)` | Simulated data with sample and population truth. Scenarios `:gaussian`, `:mixture`, `:skewed`, `:roy`, `:weak_iv`. |
| `RawData(formula_y, formula_d, df)` | Data and formulas. |
| `setup_default_priors(raw; slopes, r)` | The calibrated priors. `r = :auto` sets the Σ scale from the data under `sigma_scale = :fixed`; under the default `:hier` it only sets r's starting value. |
| `InputParams(; kwargs...)` | Sampler settings. |
| `dpm_init(raw, priors, params; rng)` | Initial state, input and empty output. |
| `dpm!(state, input, out; rng)` | Runs M sweeps, or M more if the chain has run before. |
| `effects(out, input; rng, burn, target)` | Per-draw PATE, PATT, PATU, SATT and SATU on the y scale. `target = :population` adds the sampling variation of the covariates. |
| `effects_summary(effs)` | Mean, sd, quantiles, ESS and R-hat over one or more chains. |
| `chain_diagnostics(outs, input; burn)` | R-hat and ESS for the ATE, k and α traces. |
| `rhat(chains)`, `ess_bulk(chains)` | R-hat and ESS for any scalar traces, one vector per chain. |
| `partition_summary(out; burn)` | Similarity matrix, point partition, posterior of k, separated share. Needs `latent_thin > 0`. |
| `rand_ppd(rng, out, input, x, w; burn)` | Predictive draws of a new unit's (d*, y1, y0), a 3 × (S − `burn`) matrix on the sampler's scale. |
| `dpm_ate(ynew, input)` | The new unit's gain y1 − y0 on the y scale. |
| `dpm_save(state, input, out; fname, dir)` | Writes a chain to `dir/fname.jld2`, or adds a batch to that file. Runs no sweeps. |
| `dpm_dump!(state, input, out; fname, dir, rng)` | `dpm_save`, then `M` more sweeps into a new output. |
| `dpm_load(fname, dir)` | Reads a saved chain: state, input and output, or a `Dict` of batches. |
| `dpm_combine_outputs(outputs)` | Joins saved batches into one output, in sweep order. |
| `generate_hedonic_data(n, seed)` | The older simulator, kept for old scripts and tests. |

## Testing

```julia
# sketch: not run
using Pkg
Pkg.test()
```

The full suite takes about six minutes.

## Files

```
├── Project.toml
├── README.md
├── src
│   ├── CausalMixtures.jl       # module, includes and exports
│   ├── gibbsinput.jl           # RawData, InputParams, priors, GibbsInput
│   ├── gibbsstate.jl           # sampler state
│   ├── gibbsout.jl             # saved draws (GibbsOut)
│   ├── gibbsppd.jl             # TreatmentEffects
│   ├── dpm_init.jl             # dpm_init, dpm!, warnings, saving and loading
│   ├── dpm_marginal.jl         # the marginal sampler and the burn-in hold
│   ├── dpm_gaussian.jl         # the one-component sampler
│   ├── dpm_blocked.jl          # blocked Gibbs
│   ├── dpm_gibbs.jl            # Pólya-urn Gibbs ("dpm")
│   ├── dpm_fmn.jl              # finite mixture
│   ├── sampler_functions.jl    # steps shared by the samplers
│   ├── collapsed_move.jl       # the collapsed observed-data move
│   ├── ridge_block.jl          # the ridge block
│   ├── observed_data.jl        # observed-data likelihood, gold-standard sampler
│   ├── effects.jl              # effects, effects_summary, partition_summary
│   ├── diagnostics.jl          # rhat, ess_bulk, chain_diagnostics
│   ├── dpm_ppd.jl              # rand_ppd, dpm_ate
│   ├── prior_predictive.jl     # prior simulation, used for calibration and Geweke tests
│   ├── simulate_selection.jl   # simulate_selection
│   ├── simulation_utils.jl     # setup_default_priors, generate_hedonic_data
│   └── misc_functions.jl
├── test
│   ├── runtests.jl             # the full suite
│   ├── integration/            # end-to-end runs
│   └── test*.jl                # unit tests, one file per topic
├── bench                       # validation and timing scripts with their results
└── docs
    ├── model_and_computation.md  # the model, the priors and the sampler
    └── ...                       # planning notes and briefs, kept for the record
```

## Upgrading

Several defaults changed during the sampler rewrite, and each changes the output for a given
seed. To reproduce older results, pass the old values:

- `model = "dpm", scale_data = (false, false)`. Since 2026-12-15, `InputParams()` gives
  `model = "marginal"` with `scale_data = (true, true)`. The `scale_data` default changed for every
  model, so `InputParams(model = "dpm")` now standardizes the data. Pass both values to the
  constructor. `p = InputParams(); p.model = "dpm"` keeps `sigma_scale = :hier`, which `dpm` does
  not support, and `dpm_init` stops with an error.
- `collapsed_move = :none`. The move became the default for `marginal` on 2026-12-03
  (`ba3efdc`) and for `gaussian` on 2026-12-04 (`abc4192`).
- `burnin_hold = 0`. The hold became the default on 2026-12-06 (`a9de8c6`). It also takes one
  draw from the chain's generator for its fit.
- `sigma_scale = :fixed`. The learned Σ scale became the default for `marginal` and `gaussian` on
  2026-11-27 (`942ecdb`).
- `setup_default_priors(raw)` replaced `setup_default_priors(ktot)`, which still returns the old
  diffuse prior with a deprecation warning.

The `gaussian` model used to run formulas without an intercept by default. With the collapsed
move on it now stops with an error; pass `collapsed_move = :none`.

The keyword constructor sets the model-dependent defaults of `collapsed_move` and `sigma_scale`
when it is called. Changing `params.model` afterwards does not update them. `burnin_hold = :auto`
is resolved each time it is read, so it does follow a later change of `model`, `slopes` or
`hierarchical`. For example, `p = InputParams(model = "dpm"); p.model = "marginal"` gets the hold
but keeps `collapsed_move = :none`. The positional `InputParams(...)` constructors give
`burnin_hold = 0`, and the forms with fewer than 17 arguments also give `collapsed_move = :none`.

Saved batches. Before 2026-12-15, `dpm_combine_outputs` dropped `out_hyper`, `out_sep` and
`out_r`, sorted `"out-12001:18000"` before `"out-6001:12000"`, and appended into the first batch it was
given. It now keeps every field, sorts by sweep, leaves its input unchanged, and checks each batch
against its key. `dpm_dump!` used to write a wrong key when `out` held more than its last `M`
sweeps; `dpm_combine_outputs` now stops with an error that names such a key.

Saved objects. The field `InputParams.burnin_hold` was added on 2026-12-06 (`c4d1ab7`), so a
`GibbsInput`, or anything holding one, saved before then no longer loads:
`Serialization.deserialize` fails, and JLD2 returns a reconstructed type at best. Such a chain
cannot be continued. Rebuild the input with `dpm_init` from the same data, priors and params, and
run it again. Saved `GibbsOut` draws without the input are not affected. Saves made between
`c4d1ab7` and `a9de8c6`, when the field was an `Int64`, still load with their integer value, but
a save holding `burnin_hold = :auto` cannot be read by an earlier version.

`Effects` has had a field `target` since 2026-12-23 (`afeaacb`), so an `Effects` value saved
before then may not load. Recompute it with `effects` from the saved output and input.

Bench records. Records made before the move became the default (2026-12-03 for marginal,
2026-12-04 for gaussian) ran without it. The scripts with fully pinned settings (`bench/coverage.jl` with `move=none`,
`bench/phase6a_prime_ar.jl`, `bench/phase6c.jl`) pin `collapsed_move = :none`; the older phase 4
and 5 scripts do not, and no longer reproduce their records. Every bench script recorded before
the hold became the default pins `burnin_hold = 0`; `bench/phase7_confirm.jl` sets it per arm.

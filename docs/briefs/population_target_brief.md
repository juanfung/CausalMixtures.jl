# Brief: population-target intervals in `effects`

Status: revised after a fresh critique (2026-12-23); ready for the implementer. The user approved an opt-in version (option B) and deferred the
question of making it the default (option C) until there is evidence.

## Why

`effects` averages each draw's TT(x, w) over the sample's treated units and gives every unit the
same weight in every draw. The interval treats the sample's covariates as the whole population. In
coverage tier 2 the 95% interval covered the population PATT in 78% (`:roy`) and 83% (`:skewed`)
of replications at r2 = 0.95 (`bench/coverage_tiers.md`, finding 1).

The standard remedy is the Bayesian bootstrap (Rubin 1981): per posterior draw, draw one set of
Dirichlet(1, ..., 1) weights over the units and take weighted averages.

**Prediction from recorded runs** (`bench/pop_target_predict.md`, no refitting). Adding the omitted
covariate variance to the recorded posterior sds predicts for PATT at r2 = 0.95:

| Cell | Recorded coverage | Predicted | Width ratio | Predicted half-width / sd(error) |
|---|---|---|---|---|
| `:roy` | 0.783 | 0.967 | 1.28 | 1.89 |
| `:skewed` | 0.833 | 0.950 | 1.28 | 1.68 |
| `:gaussian` (tier 1, `:hier`) | 0.910 | 0.980 | 1.24 | not usable (outlier reps) |

The last column gives a more cautious reading: by a normal approximation 1.89 and 1.68 mean about
94% and 91%. At r2 = 0.5 the width grows by at most 1.3%. The first two rows reuse the replications that
raised the flag, so on new data expect a higher starting point and a smaller gain.

**Independent simulation (the critic).** 600 replications per cell at n = 2000 on the same DGPs, with
a Laplace posterior of the one-component model instead of the sampler. PATT coverage at r2 = 0.95 rose
from 0.868 to 0.942 (`:roy`), 0.888 to 0.955 (`:gaussian`) and 0.875 to 0.947 (`:skewed`). So the
method is sound on these DGPs. The confirming run checks our implementation with the real sampler.

## Design

**Keyword.** `effects(out, input; ..., target = :conditional)`. `:conditional` (default) is today's
behaviour. `:population` uses the weights. Any other value throws an `ArgumentError`.

**Definitions.** For draw t under `:population`, w ~ Dirichlet(1, ..., 1) over all n units, one
vector shared by the three estimands:
- PATE = sum_i w_i x_i'(beta1 - beta0), averaged over the mixture as now;
- PATT = sum_{d_i = 1} w_i TT(x_i, w_i) / sum_{d_i = 1} w_i;
- PATU likewise with TUT over d_i = 0.

`satt` and `satu` are sample estimands and do not change under either target.

**The realized treatment is kept in the average.** The model gives P(d = 1 | x, w), so its coherent
posterior for PATT would weight unit i by w_i P_i(theta) over all n units. We keep the realized d_i.
This is a calibrated approximation and not the model's posterior: d enters both theta's posterior
and the weights, as if independently. The reasons to keep it are that the posterior mean stays
where it is today (exactly, since the renormalized weights have mean 1/n_1; medians and quantile
midpoints can move) and that the average does not lean on the fitted propensity a second time. In the
critic's simulation the two versions had the same coverage, and the mean shifted by less than 0.1
posterior sd. One consequence to document: PATE = P(d=1) PATT + P(d=0) PATU does not hold draw by
draw.

**Random numbers.**
- `:conditional` gives bit-identical output to today for the same `rng` and leaves `rng` in the same
  state.
- `:population` seeds a separate stream for the weights, `Xoshiro(rand(copy(rng), UInt64))`, before
  the loop, so the mixture draws are the same under both targets. After the pass it advances the
  caller's `rng` once with `rand(rng, UInt64)`. Without that step `effects` would never advance `rng`
  for `gaussian`, `blocked` and `fmn` (nor for `marginal` and `dpm` with `weights = :mean, n_g0 = 0`),
  and several chains called with one `rng` would share their weights. R-hat does not show that.
- `copy(rng)` works for `Xoshiro`, `MersenneTwister` and the default `TaskLocalRNG`.

**Both targets from one pass.** An internal function computes both targets from the same mixture
draws and the same TT and TUT evaluations, for the bench harness; `effects` calls it too. The
`:conditional` averages keep today's arithmetic (`xbar = vec(mean(X, dims=1))`, unweighted sums,
division by `max(n_1, 1)`), because a weighted sum with equal weights differs in the last bits. An
empty group gives 0 under both targets, as now, not NaN. No n x draws matrix is stored.

**`Effects` records its target.** Add a field `target::Symbol`. Keep the five-argument constructor
(it means `:conditional`). `effects_summary` throws an `ArgumentError` when the chains have
different targets.

**R-hat and ESS.** The weights are independent across draws, so under `:population` they add
independent noise: R-hat falls and ESS rises without the chain mixing any better. Convergence must
be judged with `target = :conditional`. The docstrings of `effects` and `effects_summary` and the
README say so.

## Tests (`test/test_effects.jl`)

1. `:conditional` equals (`==`) a verbatim copy of the old loop kept in the test file, including the
   state of `rng` afterwards, for all five models. No recorded constants: they would break across
   Julia versions.
2. One fixed set of parameters repeated over many draws (`gaussian`, no mixture noise), with
   sd(y) != 1. The `:population` draws have the conditional value as their mean, and exact moments:
   - Var(PATE) = s^2 / (n + 1), with s^2 = (1/n) sum_i (Delta_i - mean)^2; PATT and PATU the same
     with their own group's size and TT or TUT values;
   - Cov(PATE, PATT) = (n_1 / n) c / (n_1 + 1), with c the covariance (divisor n_1) of Delta and TT
     over the treated. It fails if the estimands draw separate weights.
   Tolerance: 4 Monte Carlo standard errors, fixed seed; state the number of draws.
3. Two calls on one `rng` object give different `:population` draws, for `gaussian` and for the
   default global RNG.
4. Same seed: `satt` and `satu` are equal under both targets; the one-pass function equals two
   separate calls; a short `marginal` run gives finite values and the same mixture draws.
5. An empty treated group, an unknown target, mixed targets in `effects_summary`, and the
   five-argument constructor.
6. Planted bugs, checked by hand and reported, not committed: one weight vector reused for all draws
   (fails 2); separate weights per estimand (fails 2's covariance); no advance of `rng` (fails 3).

The sampler does not change, so no Geweke run is needed.

## Confirming run

**Cells.** `:roy`, `:skewed` and `:gaussian`, r2 = 0.95, iv = 1, diagnostic, n = 2000, 60
replications each, README defaults (M = 12000, thin 6, 4 chains, `n_g0 = 5`), as in the coverage
tiers. **New data:** `seed=20261223`, so none of the replications that raised the flag is reused.
The r2 = 0.5 cell suggested earlier is dropped, because the prediction already puts its width
cost at 1.3% or less.

**Cost.** Tier 2 took 528-565 s per replication per process at r2 = 0.95, so 180 replications on
8 processes take about 3.5 hours; 100 per cell would take about 5.7. The user approves the run
before it starts.

**Harness** (`bench/coverage.jl`). A key `targets=conditional` (default: today's rows and header,
byte for byte) or `targets=both`. With `both`, each of the three estimand rows gets extra columns at the
end, from the same fits: `seed0, pop_mean, pop_lo, pop_hi, pop_rhat, pop_ess`. `HEADER` is used by the
repair, the append check and the rows, so it must follow `targets` in all three. The resume scan
stops with an error when a file of the set was written with the other `targets` or another `seed0`.
Seeds and `cellkey` do not change.

**Files and scripts.**
- `bench/pop_target_run.sh`, modelled on `bench/coverage_tiers_run.sh` (clean tree, lock, K = 8, FAILED,
  crash and warning counts), writing `bench/pop_target.csv`. Smoke output goes to
  `bench/smoke_pop_target.csv`: file sets match by prefix, so the smoke name must not start with
  the run's name.
- `bench/pop_target_summary.jl`, committed and tried on the smoke output before the run. It prints
  everything the rules below ask for.
- Identity check: `scenario=roy r2=0.95`, replication 1, with the old seed and `targets=both` gives the
  recorded tier 2 conditional columns (all except `secs`). Same Julia version as the tiers (1.12.0),
  because the seeds use `hash`.

**Rules, stated before the run.** S replications per cell (60 unless the user picks another number),
se = sqrt(0.95 * 0.05 / S).
- **Primary measure:** PATT coverage under `:population`, pooled over the three cells (180
  replications, se 0.016). Below 0.95 - 2 se = 0.918, the option under-covers. Otherwise the run shows no
  evidence of under-coverage. It does not prove 95%.
- **Per cell:** flag `*` below 0.95 - 2 se (0.894 at 60) and `c` at 0.99 or above, for all nine
  cell-estimands under both targets. What the per-cell flag can detect at S = 60:

  | True coverage | One cell passes | All three pass |
  |---|---|---|
  | 0.95 | 0.97 | 0.91 |
  | 0.92 | 0.80 | 0.51 |
  | 0.90 | 0.61 | 0.22 |
  | 0.85 | 0.18 | 0.01 |

- **A flagged cell under `:population`:** compute the median half-width over the sd of the error, over
  all replications and over the converged ones. If |mean bias| is more than half the median
  half-width, it is biased. Otherwise, if both ratios are below 1.7, the intervals are too
  narrow. Otherwise undetermined, which includes chance.
- **Paired, descriptive:** replications covered under one target only, per cell and pooled, and the
  median ratio of widths. With about 4 discordant pairs expected per cell, no test is used.
- **Mixing** (stuck: PATE or PATU R-hat > 1.1; converged: max R-hat < 1.05) uses the conditional R-hat
  only. Coverage over the converged replications is reported next to the overall coverage.
- **Check of the prediction:** the median PATT width ratio should be 1.15-1.4 in each of the three
  cells. Outside that range, find out why before writing up.

This run cannot make `:population` the default. What it leaves open for that decision: mixture
data, n = 500, and `slopes = :cluster`.

## Documentation

Follow the Style section of `docs/briefs/docs_v1_brief.md`.
- Docstrings of `effects`, `Effects` and `effects_summary`, and the header comment of `src/effects.jl`.
- README, Treatment effects: when to use which target, and to check R-hat on the default one.
- Math document: section 4.1 (definitions, the realized d_i, Rubin 1981 in the references) and the
  PATT bullet in section 5.5. Say that the weights assume units drawn independently from the population;
  survey weights and clustered samples are not handled.
- README, Upgrading: `Effects` has a new field, so an `Effects` value saved with an older version may
  not load; recompute it from the saved output.
- The coverage numbers go in after the run and after a critique of the write-up.

## Rules for the implementer

- Work in a worktree from `sampler-rewrite` at this brief's commit; small commits; never push.
- Do not start the confirming run. Hand back after the tests, the harness and a smoke run.
- Python only through `uv run`.
- Commit trailer exactly:
  `Co-Authored-By: Claude Code <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01BCojx6TzNywCRbaWNXivA4`

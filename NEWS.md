# CausalMixtures.jl news

## 0.2.0 (unreleased)

Julia 1.10 or later, with current versions of DataFrames, StatsModels, StatsBase, JLD2 and
the other dependencies.

Bug fixes, each with a test:

- Prior β draws use the covariance V0, not the precision.
- The Escobar–West α update picks its mixture component at random, as it should.
- Component labels are sampled from log weights with log-sum-exp, so extreme values no
  longer give NaN.
- Every component, including empty ones, gets a count at initialization.
- The covariance branch of `dpm_init` (`Vinv = false`) uses the right prior.
- Blocked weights are stored fresh each iteration, so saved iterations no longer alias.
- Posterior predictive covariates are built by column name and averaged over all units
  (`mean_covariates`).
- Stick-breaking draws stay below 1, so the blocked α update stays finite.
- `acf_var` and `acf_var2` no longer count lag 0 twice.
- Smaller fixes: `-` on `BlockedWeights`, `RawData` is exported, the `test = true` paths
  run, pre-1.0 helpers are fixed or removed.

Removed: `parallel_ppd.jl`, which used the wrong weights.

Deprecated: `model = "marginal"`, which is biased. A replacement is in development on the
`sampler-rewrite` branch.

Known issues:

- The new-cluster β draw in `dpm` (`new_beta_cov`, `sample_new_beta`) draws from the
  wrong distribution. `test/test_new_beta_draw.jl` marks it as broken.
- The new-cluster weight in `dpm` is biased. Prefer `model = "blocked"`.

These fixes came out of a review done with Claude Code, and the commits that it helped
write carry a Co-Authored-By line.

## 0.1.0

The original package, 2016 to 2025.

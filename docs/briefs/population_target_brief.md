# Brief: population-target intervals in `effects`

Status: draft, for critique. The user approved an opt-in version (option B) and deferred the
question of making it the default (option C) until there is evidence.

## Why

`effects` averages each draw's TT(x, w) over the sample's treated units and gives every unit the
same weight in every draw. The interval treats the sample's covariates as the whole population. In
coverage tier 2 the 95% interval covered the population PATT in 78% (`:roy`) and 83% (`:skewed`)
of replications at r2 = 0.95 (`bench/coverage_tiers.md`, finding 1).

The standard remedy is the Bayesian bootstrap (Rubin 1981): per posterior draw, draw one set of
Dirichlet(1, ..., 1) weights over the units and take weighted averages.

**Prediction from recorded runs** (`bench/pop_target_predict.md`, no refitting). Adding the omitted
covariate variance to the recorded posterior sds predicts, for PATT at r2 = 0.95, coverage 0.967
on `:roy` (from 0.783) and 0.950 on `:skewed` (from 0.833), with intervals 1.28 times as wide. At
r2 = 0.5 the width changes by about 1% or less. It is an approximation on the same replications that
raised the flag, so it needs a confirming run on new data.

## Design

**Keyword.** `effects(out, input; ..., target = :conditional)`. `:conditional` (default) is today's
behaviour. `:population` uses the weights. Any other value throws an `ArgumentError`.

**Definitions.** For draw t under `:population`, w ~ Dirichlet(1, ..., 1) over all n units, one
vector shared by the three estimands:
- PATE = sum_i w_i x_i'(beta1 - beta0), averaged over the mixture as now;
- PATT = sum_{d_i = 1} w_i TT(x_i, w_i) / sum_{d_i = 1} w_i;
- PATU likewise with TUT over d_i = 0.

`satt` and `satu` are sample estimands and do not change under either target.

**The realized treatment is kept in the average.** Because the model gives P(d = 1 | x, w), PATT could
instead weight every unit by its model treatment probability. We keep the realized d_i: the
posterior mean stays where it is today, so the option changes the uncertainty and not the
estimate, and the average does not lean on the fitted propensity a second time.

**Random numbers.** `target = :conditional` must give bit-identical output to today for the same
`rng`, and must leave `rng` in the same state. Under `:population` the weights come from a separate
stream, `Xoshiro(rand(copy(rng), UInt64))`, taken before the loop. The mixture draws are then the
same under both targets, and `rng` ends in the same state. `copy(TaskLocalRNG())` must work.

**Both targets from one pass.** An internal function computes both targets from the same mixture
draws and the same TT and TUT values, for the bench harness. `effects` calls the same code, so
there is one implementation of the averages. No n x draws matrix is stored.

**`Effects` records its target.** Add a field `target::Symbol`. Keep the five-argument constructor
(it means `:conditional`). `effects_summary` throws an `ArgumentError` when the chains have
different targets.

**R-hat and ESS.** The weights are independent across draws, so under `:population` they add
independent noise: R-hat falls and ESS rises without the chain mixing any better. Convergence must
be judged with `target = :conditional`. The docstrings of `effects` and `effects_summary` and the
README say so.

## Tests (`test/test_effects.jl`)

1. `:conditional` is bit-identical to the code at this brief's commit, including the state of `rng`
   afterwards, for all five models. Record the expected values from that commit first.
2. With one fixed set of parameters repeated over many draws (`gaussian`, so no mixture noise), the
   `:population` draws of each estimand have the conditional value as their mean and the exact
   variance of a Dirichlet(1, ..., 1) weighted mean within Monte Carlo error: for PATE,
   var = s^2 / (n + 1) with s^2 = (1/n) sum_i (Delta_i - mean)^2; for PATT the same with n_1 and the
   TT values of the treated, since the weights renormalized within a group are again
   Dirichlet(1, ..., 1).
3. The identity n PATE = n_1 PATT + n_0 PATU does not hold for these estimands in general, so do
   not test it.
4. Same `rng` seed: `satt` and `satu` equal under both targets; both-in-one-pass equals two
   separate calls.
5. `ArgumentError` for an unknown target and for mixed targets in `effects_summary`; the
   five-argument constructor; the default global RNG works.
6. Planted bug, checked by hand and reported, not committed: one weight vector reused for all draws
   must fail test 2.

The sampler does not change, so no Geweke run is needed.

## Confirming run

**Cells.** `:roy`, `:skewed` and `:gaussian`, r2 = 0.95, iv = 1, diagnostic, n = 2000, 60
replications each, README defaults (M = 12000, thin 6, 4 chains, `n_g0 = 5`), as in the coverage
tiers. **New data:** `seed=20261223`, so none of the replications that raised the flag is reused.
The r2 = 0.5 cell suggested earlier is dropped, because the prediction already puts its width
cost at about 1%.

**Cost.** Tier 2 took 528-565 s per replication per process at r2 = 0.95, so 180 replications on
8 processes take about 3.5 hours.

**Harness** (`bench/coverage.jl`). A key `targets=conditional` (default, today's rows and header) or
`targets=both`. With `both`, each replication writes the three conditional rows as today, plus the
population interval from the same fits in extra columns at the end: `pop_mean, pop_lo, pop_hi,
pop_rhat, pop_ess`. Seeds and `cellkey` do not change. Identity check: one recorded tier 2
replication rerun with `targets=both` and the old seed gives the recorded conditional columns
(all except `secs`).

**Rules, stated before the run.** S = 60, se = sqrt(0.95 * 0.05 / 60) = 0.028.
- **Coverage flag** as in the coverage tiers: below 0.95 - 2 se = 0.894, for each of the nine
  cell-estimands under each target.
- **The option works** if PATT under `:population` is unflagged in all three cells. If a cell is
  flagged, report the ratio of the median half-width to the sd of the error, and |bias| against half
  the median half-width, and say which of the two is the problem.
- **Paired comparison**, per cell and estimand: replications covered under one target only
  (McNemar table), and the median ratio of widths.
- **Mixing** (stuck, converged) is judged on the conditional R-hat only. Coverage over the
  converged replications is reported next to the overall coverage.
- **The prediction is checked:** the median PATT width ratio should be 1.2-1.4 on `:roy` and
  `:skewed`. Outside that range, find out why before writing up.

This run cannot make `:population` the default. What it leaves open for that decision: mixture
data, n = 500, and `slopes = :cluster`.

## Documentation

Follow the Style section of `docs/briefs/docs_v1_brief.md`.
- Docstrings of `effects`, `Effects` and `effects_summary`, and the header comment of `src/effects.jl`.
- README, Treatment effects: when to use which target, and to check R-hat on the default one.
- Math document: section 4.1 (definitions, the realized d_i, Rubin 1981 in the references) and the
  PATT bullet in section 5.5. Say that the weights assume units drawn independently from the population;
  survey weights and clustered samples are not handled.
- The coverage numbers go in after the run and after a critique of the write-up.

## Rules for the implementer

- Work in a worktree from `sampler-rewrite` at this brief's commit; small commits; never push.
- Do not start the confirming run. Hand back after the tests, the harness and a smoke run.
- Python only through `uv run`.
- Commit trailer exactly:
  `Co-Authored-By: Claude Code <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01BCojx6TzNywCRbaWNXivA4`

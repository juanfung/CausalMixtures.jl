# Phase 6f: `collapsed_move = :all` becomes the gaussian-model default too

Recorded 2026-12-04 on an Apple M2 with Julia 1.12.0.

- **Brief:** `docs/briefs/phase6f_brief.md`, revised after the plan critique. Its rule was fixed
  before the run.
- **Decision:** the user approved `:all` for the gaussian model if the coordinator recommended it.
  After the run, the user separately approved the break for formulas without an intercept.

## Mixing (`bench/phase6f_summary.md`)

**Code:**
- Harness: `bench/phase6e_z03.jl`, with new keys `dgp`, `gamma`, `n` and `models`. With default
  keys it reproduces 6e's z03 rows bit for bit.
- Launcher: `bench/phase6f_run.sh`.
- Summary: `bench/phase6f_summary.jl`, written and reviewed before the run.

**Run:** gaussian model, 20 datasets per family, 4 chains × 6000 sweeps, chain seeds shared
across arms. 15:53–16:04 on 8 processes, with 0 failures.

**Statistic:** per dataset, r = (min-estimand ESS ratio `:all`/`:none`) ÷ (time ratio
`:all`/`:none`). The min-estimand ESS is the smallest of PATE, PATT and PATU, so r is the gain on
the bottleneck estimand per unit of time.

| Family | median r `:all` (90% CI) | r `:outcome` | min-ESS ratio | time ratio | R-hat > 1.1, `:none` / `:outcome` / `:all` |
|---|---|---|---|---|---|
| z03, weak IV (not ruled on) | 2.15 (1.57–3.18) | 3.19 | 5.29 | 2.46 | 16 / 1 / 1 |
| base hedonic (moderate IV) | 1.88 (1.24–2.52) | 2.04 | 4.15 | 1.96 | 3 / 0 / 0 |
| z3 (strong IV) | 1.43 (1.20–1.54) | 1.61 | 3.31 | 2.50 | 0 / 0 / 0 |
| `simulate_selection` gaussian, n = 500 | 1.37 (1.12–1.85) | 1.79 | 3.28 | 2.28 | 0 / 0 / 0 |
| the same, n = 2000 | 1.65 (1.29–1.85) | 1.95 | 3.86 | 2.33 | 0 / 0 / 0 |

**Rule:** every new family's median r ≥ 1.0, so the rule recommends `:all`.
- Every CI lower bound is above 1.1.
- `:outcome` has a somewhat higher r on the gaussian model. That was pre-stated as an option to
  mention, not to adopt. One `:all` default for both models is simpler, and `:all` is what 6d
  tested on mixtures.

## Geweke (`bench/geweke_4g_long.md`, last section)

Gaussian `:cluster :all`, fixed proposal, `sigma_scale = :hier`, seed 1. All pass the rule (< 3.5):

| Run | Sweeps | max \|z\| |
|---|---|---|
| default | 500k | 2.66 |
| R3 | 200k | 2.70 |
| ridge block | 200k | 1.94 |
| `collapsed_steps = 20` | 200k | 2.50 |

## The default change

**Commits:** `abc4192`, `5625972`, `63b236a`, `500763e`, plus review fixes.

**Behaviour:**
- `InputParams(; model)` gives `:all` for `marginal` and `gaussian`, and `:none` otherwise.
- **The approved break:** gaussian formulas without an intercept in both formulas now error at
  `dpm_init`, saying to pass `collapsed_move = :none`.
- 6e's burn-in warnings apply to the gaussian sampler too, with the same sweep counter. Test mode
  stays silent.

**Tests:**
- `test_samplers.jl:16` and the "no warnings" cases are pinned to `:none`.
- New gaussian cases: default on, both warnings, and the no-intercept error.
- In-suite Geweke runs gaussian `:all` with `HIERR`. The review fix asserts that the learned-scale
  statistics are present.
- Several gaussian tests with default settings now run with the move on, and they pass. They print
  adaptation warnings, and they now test "sampler + move".

**Checks:**
- The full suite, `5625972`: **2857 pass, 0 fail.** The earlier `test_auto_scale.jl` failure was
  fixed in d9ebcbe.
- Geweke smoke after the review fix: 16 of 16 pass.
- Independent review: "approve after fixes", all minor. Applied: the HIERR assertion and the
  handoff update. Not applied: pinning `:none` in tests that mean the plain sampler. Optional.

## Separate fix in this session: `test_auto_scale.jl` (d9ebcbe)

- **Cause:** the failure dates from 942ecdb (`sigma_scale = :hier` default). Under `:hier`, `r =
  :auto` is only a starting value, so the Phase 6a check had stopped testing `:auto`.
- **Fix:** pinned `sigma_scale = :fixed`.
- **Side finding:** under `:hier`, the gaussian PATU 2.5% bound on this hedonic dataset sits on the
  population truth. 5 of 10 chain seeds cover it, against 10 of 10 under `:fixed`. This is a
  question for a coverage tier.

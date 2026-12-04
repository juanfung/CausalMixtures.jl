# Phase 6e: `collapsed_move = :all` becomes the marginal default

Recorded 2026-12-03 on an Apple M2 with Julia 1.12.0.

- **Brief:** `docs/briefs/phase6e_brief.md`, revised after the plan critique. Its rules were fixed
  before the run.
- **Decision:** the user's, after Phase 6d (`bench/phase6d.md`, last section). `:all` becomes the
  default for `model = "marginal"` only. `sd_intercept_d` stays 0.5, and the gaussian model stays
  at `:none`.

## Part A: the z03 multi-seed check

**Code:** `bench/phase6e_z03.jl` (reviewed and smoke-tested) and `bench/phase6e_z03_summary.jl`
(written before the run). Tables are in `bench/phase6e_z03_summary.md`.

**Run:** 20 weak-IV hedonic datasets, `generate_hedonic_data(500, s; gamma = [-1, 1, 0.3])`.
- 4 chains × 6000 sweeps, with paired chain seeds.
- 19:28–19:35 on 8 processes, with 0 failures.

**Marginal model**, median paired ESS-bulk ratio (90% CI):

| | PATE | PATT | PATU |
|---|---|---|---|
| `:all` / `:none` | 3.17 (2.47–4.57) | 2.06 (1.80–2.60) | 3.81 (3.32–4.51) |
| `:outcome` / `:none` | 4.13 (2.87–4.59) | 2.31 (2.12–2.87) | 3.70 (3.34–4.64) |
| `:all` / `:outcome` | 0.91 (0.79–0.99) | 0.92 (0.81–1.08) | 0.96 (0.82–1.10) |

- **R-hat failures:** datasets with PATE or PATU R-hat > 1.1 numbered 12 under `:none`, 0 under
  `:outcome` and 0 under `:all`.
- **Time:** ×1.11 for both moves.
- **Agreement:** posterior means agree with `:none` to within about 0.1 posterior sd.

**Pre-stated reading:**
- (1) is passed.
- (2) is not met: `:outcome` is about 8% ahead, but not by the pre-stated margin.
- (3) does not trigger a stop.
- So the approved `:all` default goes ahead. The single-dataset gap from 4g (PATT 11.5 vs 24.1) was
  not typical.

**Gaussian model** (reported only):
- ESS ratio `:all`/`:none` is 5.67 / 2.84 / 7.70 (PATE / PATT / PATU).
- R-hat failures drop from 16 to 1.
- The move costs ×2.46 in time on this fast sampler, and ESS per second still improves ×1.1–3.2.
- This makes it a candidate for a later default decision. No change was made.

## Part B: the default change

**Commits:**
- `ba3efdc`, `b23d284`, `c9821fd`, `87c7e9a`;
- review fixes `542c8ab` and `f3e3752`.

**Behaviour:**
- `InputParams(; model = "marginal")` now gives `collapsed_move = :all`. Every other model gets
  `:none`, and so does the positional pre-4g constructor.
- **Adaptive sweeps.** Sweeps 1 to `collapsed_adapt` (1000, counted across `dpm!` calls) adapt the
  proposal using the current state. They are not π-invariant, so they must be discarded as burn-in.
  Two new warnings enforce this, and they fire even with `verbose = false`:
  - **`dpm!`** warns when no post-adaptation sweep has run yet. It stays silent in test mode.
  - **`effects`** warns when the first kept draw is adaptive.
    - The rule is `sweep0 + (burn+1)·thin <= collapsed_adapt`.
    - `GibbsOut.sweep0` is a new field: the number of sweeps run before the output's first draw.
      It handles the continuation pattern.
    - This rule is exact. It replaces the brief's `burn·thin < collapsed_adapt`, which could warn
      when thin > 1 even though no kept draw was adaptive.
- **No intercept.** Data without an intercept in both formulas now gets an error that names the
  default and says to pass `collapsed_move = :none`.

**Bench scripts:**
- `bench/coverage.jl` has a `move=` key, default `none`, and a `move` column. It refuses to mix
  moves within one file set, or to append to a pre-6e header. `bench/coverage_summary.jl` groups by
  move.
- `bench/phase6a_prime_ar.jl` and `bench/phase6c.jl` pin `:none`.
- The pinned `coverage.jl` reproduces tier 1 exactly, on every non-timing column, in two cells
  (mixture 500 r2 0.5 and gaussian 500 r2 0.5, reps 1–2). The implementer and the reviewer each
  checked one cell.

**Geweke,** marginal `:cluster :all` (`CM_HIERR=1`; `bench/geweke_4g_long.md`). All passed at the
first seed:

| Configuration | Draws | max \|z\| |
|---|---|---|
| hierarchical intercepts | 500k | 3.01 |
| `hierarchical = false` | 200k | 2.10 |
| `ridge_block` | 200k | 2.20 |
| R3 (`sigma23_step`) | 200k | 2.88 |

- The in-suite Geweke now tests marginal `:common :all` with `sigma_scale = :hier`.
- `label_step = :augmented` with the move remains unvalidated, because the harness cannot toggle
  it.

**Tests:**
- **Full suite on the final tree (f3e3752):** 2,839 pass and 1 fails. The implementer's run before the review fixes gave 2,837 pass and 1 fail; the fixes added 2 tests.
- Short marginal test runs now print the adaptation warning (about 95 lines). They pass.
- **One failure that predates this change:** `test/test_auto_scale.jl:53`, ":auto on the hedonic
  data". It uses the gaussian model with the move off, and it fails identically at 16f121b, which
  was checked by both the implementer and the reviewer. It is outside 6e.

**Gate:**
- Plan critique → brief revised.
- Harness review → fixes → smoke test → run.
- Implementation → independent review ("approve after fixes") → fixes.
- A full-suite run on the final tree.

## Still open

- **The gaussian-model default:** Part A suggests `:all` would also help there. That needs the
  user's decision.
- **Mixture n = 2000 mixing** (stuck in 43–70% of reps, Phase 6d) is the next candidate phase.
  `sd_intercept_d = 1` is worth revisiting after it.
- **`test_auto_scale.jl:53`**, the failure that predates this change.
- **`label_step = :augmented`** with the move, unvalidated.

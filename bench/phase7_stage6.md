# Phase 7 stage 6: the burn-in hold becomes the marginal default

Recorded 2026-12-06 on an Apple M2 with Julia 1.12.0.

- **Plan:** `docs/briefs/phase7_flip_brief.md`, revised after a plan critique. The rules were stated
  before the runs.
- **Evidence for the flip:** `bench/phase7_confirm.md`.
- **Decision:** the user approved the flip and both checks on 2026-12-06.

## A. The default change

**Commits:** `a9de8c6`, `a30a649`, `a4f8cd7`, `db846bb`. Implemented in a worktree, reviewed
independently ("approve"), and merged after B2 finished.

**The setting.** `InputParams(; burnin_hold = :auto)`.
- `hold_sweeps(p)` resolves it each time it is read: 500 for `marginal` + `:common` + hierarchical,
  and 0 otherwise.
- An explicit Int sets the length directly. An explicit Int > 0 out of that scope throws.
- `:auto` follows later changes to `model`, `slopes` or `hierarchical`, and never throws.
- The positional constructors give 0.

**What changes for users:**
- Every marginal `:common` hierarchical seed's output changes. The old bench scripts pin
  `burnin_hold = 0`, so their recorded results still reproduce.
- **Saved inputs:** saves made with Phase 7's Int64 field still load, contrary to what the brief
  expected. A save holding `:auto` cannot be read by an earlier version.

**Bit-identity (reviewer).** Explicit holds of 0, 500 and 30, and the out-of-scope defaults, give
the same output as before the change.

**Tests:**
- `test_burnin_hold.jl`: 277 tests.
- Three existing tests are pinned to `burnin_hold = 0`: the 6e move-warning testset, the effects
  y-scale test, and the sigma-scale r-wiring run.
- The full suite on the merged tree (`fac67b6` + A + docs): **3136 pass, 0 fail**, 6.1 min.

## B1. Timing (`bench/phase7_timing_summary.md`)

One process, ABBA order, 3 reps per cell, and the chain split into fit / sweeps 1–500 / 501–6000.

| Cell | F/D whole chain (median) | Fit | Per sweep after the hold |
|---|---|---|---|
| mixture n = 2000 r2 = 0.95 | 1.017 | 0.37 s, 1.3% | 1.008 |
| mixture n = 500 r2 = 0.95 | 1.011 | 0.09 s, 1.3% | 0.999 |

Both are below the pre-stated 1.10 bar, and no ratio is above 1.5. The cost of about 1–2% is the
fit. The confirmation run's rough estimate of 5–17% (F against L, on different processes and
chain paths) overstated it.

## B2. The hold plus 2× M (`bench/phase7_fl_summary.md`)

**Run:** arm G is F with M = 12000 and thin 6. It ran on the 28 n = 2000 reps that F left stuck,
from 13:33 to 14:09 on 7 processes, with 0 failures.
- The exact check passed: G's first 6000 sweeps equal F's chain bit for bit.
- The window check passed (max z 0.052).

| | Stuck (of 28) | Median max R-hat | Trapped reps |
|---|---|---|---|
| F (the hold) | 28 (selected) | 1.148 | 0 |
| G (the hold + 2× M) | **4** | 1.059 | 0 |
| L (2× M, no hold) | 5 | 1.052 | 2 |

**Results under the pre-stated rules:**
- **Rule: G stuck in ≤ 14 of 28. Pass, so "the hold plus about 2× M" is confirmed.**
- **Paired G vs L:** McNemar 4 / 5, one-sided p = 0.75. There is no sign that the hold costs
  long-run mixing.
- **Rep 52, the near-miss:** under G, chain 3 moves back toward the other chains. Its PATT goes
  from 0.32 to 0.80, against about 1.03 for the others. It is not trapped, and its R-hat is 1.14.

**Caveats:**
- The reps were selected on F's R-hat, so part of the fall is regression to the mean.
- The overlap of G's window with the selection window pushes the other way.
- The evidence covers only the mixture n = 2000 cells with 4 chains.

## Documentation

- **README:** the `:auto` entry, the cost, and the run-length guidance: at n ≈ 2000, run about 2×
  the sweeps.
- **Handoff:** the stage-6 row.

## Open

- An unselected run of the hold plus 2× M on all 100 n = 2000 reps, about 2.2 h. It was offered
  and has not been run.
- Split–merge stays deferred: longer chains are enough (`bench/phase7_confirm.md`).

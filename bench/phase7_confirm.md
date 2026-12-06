# Phase 7 confirmation: the burn-in hold (F6) and 2× M

Recorded 2026-12-06 on an Apple M2 with Julia 1.12.0.

- **Plan:** `docs/briefs/phase7_f6_brief.md`, revised after a plan critique. Its rules were stated
  before the run.
- **Harness:** `bench/phase7_confirm*.jl`, reviewed before the run. The arm-D check reproduced 6d
  bit for bit (`bench/phase7_confirm_check_output.txt`).
- **Summary:** `bench/phase7_confirm_summary.md`, written by a script fixed before any results.

## What was run

08:20–12:34, 8 processes, 0 failed tasks.

| Arm | What it is | Cells |
|---|---|---|
| D | The current default; 6d's arm-D rows, reused | all 6 of 6d's cells |
| F | D + `burnin_hold = 500` | all 6 (gaussian cells: reps 1–50) |
| L | D with 2× M and 2× thin (M = 12000) | the two mixture n = 2000 cells |

## Results under the pre-stated rules

- **Rule 1 passes (primary).** On the mixture n = 2000 cells, pooled:
  - reps with a trapped chain: D 14 of 100, F 0 of 100, exact McNemar one-sided p = 0.0001;
  - the guard holds: the stuck rate (PATE or PATU R-hat > 1.1) is 0.37 under D and 0.28 under F;
  - the result is the same under both D trap classifications.
- **Rule 2 passes (harm).** 0 harm flags, and none on the n = 2000 cells. On mixture n = 2000
  r2 = 0.95, F's RMSE is 0.32–0.67× D's.
- **Split–merge rule:** of the 23 reps D left stuck without a trap, 3 are still stuck under L. That
  is well under the halving bar. **Run-longer guidance suffices, so split–merge is not specced
  now.**

## Critique of the conclusions (fresh context), as adopted

Verdict: **yes, with conditions.** No outcome flips. The rules were applied as stated, and the
summary script has no bug that changes a verdict.

**1. The coverage drop at mixture n = 500 r2 = 0.95 (PATT 0.86 → 0.83) is real, but F's coverage
is the honest one.**
- The drop is significant (McNemar 5/0, p = 0.031). The loss is 0.033, under the 0.05 bar, so it is
  correctly not flagged.
- In the 33 reps that D leaves stuck, D's coverage comes from between-chain spread. Its mean width
  is 1.08 against F's 0.77, at equal RMSE. In the other 117 reps the two arms match.
- Of the 5 reps where D covers and F misses, 1 is a D trap, 2 have a straggler chain below the
  threshold, and 2 sit on the boundary.
- The cause is PATT's known bias, about −0.17 in both arms. That is out of scope. **F does not fix
  PATT under-coverage:** under F it is 0.78–0.85 at r2 = 0.5.

**2. F has 0 traps under the definition, plus 1 near-miss it introduced.**
- The near-miss is mixture n = 2000 r2 = 0.95, rep 52, chain 3. Its PATT is 0.32 against 1.03 for
  the other chains, 6.1 sd off. Its separated share is 0.090, just under the 0.10 cutoff.
- D's chains agree in that rep.
- Counted as a trap, rule 1 still passes (14 / 1, p = 0.0005).
- **So say "F removes almost all traps", not "all".** Late or rare entry is still possible, as stage
  1 showed (one arm-1 chain).

**3. F's remaining stuck reps are slow mixing, and 2× M is the remedy. This is plausible but not
tested as a combination.**
- 27 of F's 28 stuck reps at n = 2000 have every chain within 2 sd and no separation. Their R-hat
  is mostly PATU at 1.11–1.25.
- Under L, only 5 of those 28 reps are stuck, and 2 of those 5 are D-trap reps.
- F does nothing for slow mixing: 17 of 23 slow-class reps stuck under F, against 3 of 23 under L.
- L does nothing for traps: 13 of 14 trapped reps stay stuck.
- **So the guidance is F *and* longer chains.** No arm ran F together with M = 12000. A targeted
  check would settle it: the 28 F-stuck reps at M = 12000, about 5 CPU-h.

**4. Is the split–merge result an artifact? No.**
- A longer chain lowers R-hat. That is the intended comparison, because a partition move would gain
  at most about 2× ESS.
- Regression to the mean is bounded. F's same-length chains on a fresh stream still leave 17 of 23
  stuck.
- The evidence covers n = 2000, 4 chains and the default settings only.

**5. The cost is likely above the brief's assumed 1.5%.**
- F against L, timed in the same run: 1.17× per sweep at r2 = 0.95 and 1.05× at r2 = 0.5.
- F against 6d's D is noisy, because 6d ran its arms concurrently.
- The 300-sweep one-cluster fit is a fixed cost per chain, so it is a large share of short runs.
- A one-process D-vs-F timing check of about 10 minutes would settle it.

**6. Scope and API hazards for a default flip.**
- **Tested scope:** marginal, `:common`, hierarchical, iv = 1.0, `collapsed_move = :all`, sd 0.5,
  and the default steps. `ridge_block`, `:augmented` and `sigma23_step` had smoke tests only.
- **Mutated params break:** if the default is a plain `500`, then building
  `InputParams(model = "marginal")` and later changing `slopes`, `hierarchical` or `model` makes
  `dpm_init` throw. The flip should therefore resolve the default at `dpm_init` (for example
  `burnin_hold = :auto`) and do nothing outside scope.
- **Results change:** every existing seed's output changes.
- **Burn-in:** the requirement is unchanged under the defaults, because `collapsed_adapt = 1000` is
  above 500. With M ≤ 500 the whole chain is held, and a warning says so.
- **Resumed chains:** a chain resumed with 0 < batch_m < 500 holds at its current values, which may
  be a trapped state. That is valid but useless, and it should be documented.

**7. The n = 500 cells (a proxy, not a pre-stated result).** Using F's chain sds as a stand-in, D
has about 16 trap-like reps at mixture n = 500 r2 = 0.95, and F has 0. D's stuck rate there falls
from 0.22 to 0.01.

## Decision needed (the user)

1. **Should the marginal default become the hold?**
   - The scope is `:common` + hierarchical only.
   - It would be resolved at `dpm_init`, for example as `burnin_hold = :auto`, which gives 500 in
     scope and 0 elsewhere.
   - It goes through the gate: implementation, tests, then review.
2. **Optional checks before or alongside the flip:**
   - D-vs-F timing, about 10 minutes;
   - F + M = 12000 on the 28 F-stuck reps, about 5 CPU-h or about 40 minutes on 8 processes.
3. **Guidance for users:** at n ≈ 2000, run about 2× the sweeps (M = 12000, thin 6). There is no
   split–merge move for now.

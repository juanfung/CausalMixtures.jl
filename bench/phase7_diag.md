# Phase 7 stage 1: why the mixture n = 2000 chains get stuck

Recorded 2026-12-05 on an Apple M2 with Julia 1.12.0.

- **Plan:** `docs/briefs/phase7_brief.md`, revised after a plan critique. Its rules were stated
  before the run.
- **Harness:** `bench/phase7_diag*.jl`, reviewed before the run.
- **Summary:** `bench/phase7_diag_summary.md`. Its rules were fixed before any results were seen.

## What was run

The current default was replayed: arm D of Phase 6d (`collapsed_move = :all`, `sd_intercept_d =
0.5`). All 188 D1 chains reproduce 6d bit for bit. 0 tasks failed.

| Experiment | What it does |
|---|---|
| D1 | Full traces of 47 reps × 4 chains: every trapped and slow rep, plus 10 OK reps |
| D2 | Frozen-partition continuations of 33 reps |
| D5 | Scale-path profiles and a joint reset for the 15 trapped chains |
| D6 | Burn-in holds on the 14 trapped reps, 3 arms × 56 chains, with fresh seeds |
| D3 | Not run; its trigger did not fire |

## Results under the pre-stated rules

- **R1:** of the 37 stuck reps, 21 are slow and 16 are trapped. **Slow mixing is co-primary.**
- **R2:** with the partition frozen, the median ESS ratio is 5.0 (5.5 over R1's 21 slow reps).
  **The partition is the bottleneck of slow mixing.**
- **R3:** 8 chains re-entered the trap after sweep 1000, and none stayed 500 sweeps or more. **No
  genuine minor mode was detected.** D3 was not run.
- **Check (f):** it does not fire, so there is no re-plan.
- **R5:** the refitted barrier is above 20 nats in 37% of trapped states, and 4 of 15 reset chains
  stay out of T. As pooled, this reads as "no lock".
- **R6:** in arm 2, (b, m, τ²) are held at a one-cluster fit for sweeps 1–500. Chains in T after
  sweep 1500: 4 of 56, against 13 of 56 in arm 0. **This passes (≤ 1/3), so a cheap burn-in remedy
  exists (F6).**

## Critique of the conclusions (fresh context), as adopted

**1. R6 is solid, and stronger than the summary shows.** The arms are paired by chain seed.

| Measure | Arm 0 | Arm 2 | Test |
|---|---|---|---|
| In T after sweep 1500 | 13 | 4 | exact McNemar p = 0.011; rep-level p = 0.037 |
| Persistent traps (T > 90%) | 7 | 0 | p = 0.008 |
| Stuck reps among the 14 trapped reps | 11 | 3 | p ≈ 0.011 |
| Reps with R-hat > 1.2 | 9 | 0 | |

- **Arm 2's four in-T chains** are all from rep 0.95:6. They are harmless small separated
  clusters, with PATE unchanged.
- **Counting only estimate-distorting traps:** arm 0 has 8, arm 2 has 0.
- **What arm 2 does not change:** post-burn-in ESS and the estimates. PATE and PATU agree within
  0.03 in 13 of 14 reps.
- **The union column is not informative.** It counts a single draw that satisfies S.
- **Expected effect:** overall stuck rate from about 37% to about 25%.
- **Residual risk:** one arm-1 chain re-entered a harmful trap at sweep 1767, for more than 4000
  sweeps. So late entry is possible at a low rate, and no burn-in fix can prevent it.

**2. R2 is confounded, but its direction is right.**
- Freezing the partition shrinks the posterior sd of PATE to 0.46×. The frozen chain therefore
  targets a narrower conditional, and rho overstates what a partition move would gain.
- **Decomposed:** for the slow reps, the full IAT is about 160 sweeps and the frozen IAT about 72,
  which puts the between-partition IAT at about 180. So the slow variance is partition-borne.
- **But rho does not separate slow from OK reps.** The OK reps reach 3.0.
- **A quarter of the slow reps (6 of 23) are limited within the partition (rho ≤ 1.5).** That is
  the case F2 is for.
- **Realistic gain from a partition move:** at most about 2× ESS, not 5×.

**3. There are two kinds of trap, and R5's pooling hides this.**

| | Type A: inflated-scale lock | Type B: d-sorted partition at normal scale |
|---|---|---|
| Chains | 5 of 15 | 10 of 15 |
| ‖γ‖ | 1.5–3.1 | at the reference |
| τ²_d | 8–45 | 1.5–3.5 |
| Barrier | 38–168 nats | eps* ≈ 0, so the zero barrier is trivial |
| Under the reset | none stays out | the 4 that stay out are all type B |
| Example | 0.5:7:3 | |

- **F6 (arm 2) clears persistent traps of both kinds.**
- **Any valid escape move would have to move the partition.** Moving the scale alone does not free
  either kind.

**4. Recommendation.**
- Adopt F6.
- **For slow mixing,** the honest comparator is longer chains (F4, 2× M). At 2× M, R-hat − 1 of
  most slow reps (1.10–1.17) roughly halves. F1/F1-s is about 600 lines, costs about +50% per
  sweep, and carries high risk for an unproven gain of at most 2×.
- So compare against 2× M before writing a split–merge spec.

**5. Rules.**
- No outcome flips.
- Fixes to the text:
  - type A is 5 chains, not 6;
  - R2's median should run over R1's 21 slow reps.
- **Before stage 6, make T_t estimate-aware.** In D6 rep 6, it counts harmless small separated
  clusters as trapped.

## Decision needed (the user)

1. **Adopt F6 as the marginal default?**
   - Hold b and (m, τ²) at a one-cluster fit for sweeps 1–500. This is burn-in only, and those
     sweeps are discarded anyway.
   - It needs a spec, a critique, implementation and tests. Then a confirmation run on the 6d
     mixture cells, with pre-stated rules and the estimate-aware trap indicator.
2. **Slow mixing:** compare a partition move against 2× M before speccing split–merge, or defer
   it.

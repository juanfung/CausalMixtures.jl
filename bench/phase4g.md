# Phase 4g: the collapsed observed-data move (option D)

Recorded 2026-11-27 on an Apple M2, Julia 1.12.0, with single-threaded processes
(`OPENBLAS_NUM_THREADS=1`).

- **Briefs:** `docs/briefs/phase4g_brief.md` (stage 1).
- **Stage 1** (implementation, Geweke, planted bugs, smoke test): `bench/geweke_4g_long.md`,
  `bench/phase4g_smoke_output.md`.
- **The move** (`InputParams(collapsed_move = :outcome | :all)`, off by default):
  - it updates each cluster's outcome intercepts and δ = (σ12, σ13), plus a_d under `:all`, with
    the latent data integrated out;
  - it uses an adaptive random-walk MH step, then an exact joint redraw of (d*, y_miss).

## Stage 2 design

- **(A) CRN coverage-style run** (`bench/phase4g_mixing.jl`, `bench/phase4g_run.sh`):
  - data: `simulate_selection(2000; diagnostic = true, iv = 1, r2 = 0.95)`, scenarios `:mixture`
    and `:gaussian`, 20 reps;
  - model: `marginal :common` with the defaults (C3, hierarchical intercepts, `sigma_scale = :hier`);
  - arms: move off vs `:outcome`, with the same data and chain seeds;
  - chains: 4 × 6000 sweeps, 2000 draws saved per chain, the first 25% dropped, `n_g0 = 5`;
  - run time: 80 tasks, 15:56–17:13. The wall time is inflated by diagnostics running alongside.
- **(B) Hedonic data** (`bench/phase4g_smoke.jl`, 16 chains): `generate_hedonic_data(500, 1234)`
  (base) and its weak-IV variant z03, arms off / `:outcome` / `:all`.
- **Diagnosis runs** (after (A) showed stuck chains):
  - `bench/phase4g_trap_{trace,escape,delay}.jl` and their `_output.txt` files;
  - `J = 1` initialization: `bench/phase4g_mixing_J1*.csv`;
  - an `:all` arm: `bench/phase4g_mixing_all*.csv`.

## Results

### Gaussian DGP and hedonic data: a 2–6× ESS gain (one gaussian rep trapped in every arm; see the critique below)

**(A), gaussian, n = 2000** (`bench/phase4g_mixing_summary.md`):

| | Move off | `:outcome` |
|---|---|---|
| ESS/1000, PATE / PATT / PATU (median) | 39 / 97 / 35 | 112 / 198 / 101 |
| Paired ESS ratio (median) | — | 2.4 / 2.2 / 2.6 (IQR ≥ 1.9 for all three) |
| Coverage, PATE / PATT / PATU | 0.95 / 0.65 / 0.95 | 0.95 / 0.65 / 0.95 |
| Bias, RMSE | — | unchanged (paired Δ\|bias\| ≤ 0.002) |
| Seconds per task | 397 | 421 (+6%) |
| Acceptance, λ | — | 0.31, 1.31 |

**PATT under-coverage (0.65): withdrawn as a finding; see the critique below.** It is the same in both arms, and only
1 rep of 20 has R-hat > 1.1. The intervals are about half as wide as the across-rep spread. This
matches tier 1's flagged gaussian r2 = 0.95 PATT cells (0.87–0.91), here on the diagnostic DGP.
It is outside 4g; noted for the coverage tiers.

**(B), hedonic, 16 chains:**

| Data | Move | ESS/1000, PATE / PATT / PATU | R-hat PATE |
|---|---|---|---|
| base | off | 25.9 / 25.0 / 24.8 | 1.022 |
| base | `:outcome` | 67.4 / 55.1 / 65.7 | 1.012 |
| base | `:all` | 62.4 / 47.6 / 62.8 | 1.008 |
| z03 (weak IV) | off | 6.0 / 6.4 / 5.0 | 1.095 |
| z03 (weak IV) | `:outcome` | 25.1 / 24.1 / 29.8 | 1.027 |
| z03 (weak IV) | `:all` | 18.3 / 11.5 / 20.8 | 1.032 |

- Posterior means agree across arms.
- Acceptance is 0.25–0.36 per chain.
- The cost in (B) was +14–17% (the stage-1 smoke test measured +25%; these timings were taken
  alongside other jobs).
- `:outcome` is at least as good as `:all` on every estimand.

### Mixture DGP: chains trapped in separated clusters, with or without the move

**(A), mixture, n = 2000, r2 = 0.95.** The `:all` arm was run afterwards, on the same data and
chain seeds, with no other jobs alongside, so its seconds per task are not comparable.

| | Move off | `:outcome` | `:all` |
|---|---|---|---|
| ESS/1000, PATE / PATT / PATU (median) | 13 / 55 / 4 | 23 / 59 / 9 | 33 / 65 / 11 |
| Paired ESS ratio against off, PATE / PATT / PATU (median) | — | 1.8 / 0.9 / 1.5 | 1.5 / 1.2 / 1.8 |
| R-hat > 1.1, PATE / PATT / PATU | 0.30 / 0.35 / 0.55 | 0.40 / 0.40 / 0.40 | 0.25 / 0.25 / 0.35 |
| **Reps with a trapped chain** (PATE R-hat > 1.2 and separated share > 0.04) | 6 of 20 | 8 of 20 | **2 of 20** |
| Coverage, PATE / PATT / PATU | 1.00 / 0.90 / 1.00 | 0.95 / 0.95 / 1.00 | 0.95 / 0.90 / 1.00 |
| RMSE, PATE / PATT / PATU | 0.106 / 0.174 / 0.152 | 0.148 / 0.116 / 0.226 | **0.073** / 0.127 / 0.151 |

Trapped reps:
- off: 7, 10, 12, 14, 16, 20;
- `:outcome`: 1, 2, 6, 7, 8, 9, 14, 16;
- `:all`: 5, 7.

Rep 7 is trapped in every arm.

The move-off R-hat shares reproduce tier 1's `:hier` cell (0.42 / 0.36 / 0.72), the known poor
mixing that option D was meant to fix.

**What a trapped chain looks like** (rep 1, chain 3, `:outcome`; `bench/phase4g_trap_trace_output.txt`):
- In sweeps 29–49, the early transient, the sampler sorts units by d. It forms clusters 0% or
  97–100% treated, with |a_d| = 2–3, and the separated share reaches 0.6–0.97.
- All of them recombine except one: the true low-propensity type's 518 controls. Their cluster
  keeps 0 treated for the rest of the run.
- In that cluster:
  - a_d drifts down to −3.5…−4.5, a random walk over a nearly flat likelihood (Π Φ(−a_d) ≈ 1);
  - the missing-arm intercept a_1 is prior-only, and it settles at about 3–4 (scaled) because
    its hierarchical τ²₁ inflates;
  - so PATE is 1.30 against a truth of 0.50.
- **Why sorting by d is cheap here:** the d-likelihood it gains is cancelled by the labels'
  entropy cost, and y1 carries no type information in this DGP. A d-sorted partition costs little,
  so it sits in a near-flat, slowly mixing direction.

**Escape** (`bench/phase4g_trap_escape_output.txt`), from the trapped state:
- move **off**: the sampler escapes after about 4300 sweeps (separated share 0.26 → 0.00);
- move **on**: it is still trapped after 6000 sweeps.

The move does not cause the trap, but once trapped it holds the chain there longer.

**Mitigations tested:**

| Change | Result |
|---|---|
| **Delayed start**: 1000 sweeps off, then `:outcome` (adapting over sweeps 1001–2000); reps 1, 2, 6, 8, where only the move's chains got trapped | 16 of 16 chains untrapped (post-burn-in mean separated share ≤ 0.023); per-chain PATE agree within each rep. Not tested on reps where the base sampler itself traps. |
| **J = 1 initialization** (one cluster at the start); reps 7, 10, 12, 14, 16, 20, where move-off chains got trapped | **Does not help.** Trapped (same criterion) in 3 of 6 reps with the move off and 2 of 6 with it on; R-hat > 1.2 in 4 and 3 of 6. |
| **`:all`**, which moves a_d with d* integrated out, so the separated cluster's a_d is no longer a slow data-augmentation random walk | **Helps most:** 2 of 20 reps trapped (see the table above). |

## Conclusions

1. **The move is correct.** Stage 1 established this: Geweke passes in all four configurations,
   and the planted bugs are caught. Stage 2 found no sign against it.
2. **Where the posterior is (mostly) unimodal it gives 2–6× effect ESS:** the gaussian DGP and the hedonic
   data (one effective cluster).
   - The extra time is 6% in (A), 14–17% in (B) and 25% in the stage-1 smoke test.
   - There, `:outcome` is ahead of `:all`: on base hedonic 2.2–2.6× against 1.9–2.5×, on z03
     3.8–6.0× against 1.8–4.2×.
3. **On the mixture DGP at n = 2000 and r2 = 0.95, the bottleneck is the separation trap,** not
   the ridge.
   - The base sampler traps in 6 of 20 reps; the trap forms in the early transient.
   - `:outcome` does not help (8 of 20), and it holds trapped chains longer.
   - **`:all` cuts traps to 2 of 20.** It moves the separated cluster's a_d with d* integrated
     out, which removes the slow data-augmentation walk that keeps a_d (and so the cluster) sealed.
   - `:all` gives the best PATE RMSE (0.073 against 0.106), the best median ESS on every estimand,
     and R-hat > 1.1 in 25–35% of reps against 30–55%.
   - Some slow mixing remains: R-hat between 1.1 and 1.2 in a few reps, plus 2 trapped reps.
4. **Still open:**
   - the residual traps, for which candidates are a split–merge move for d-sorted clusters, a
     delayed start (`collapsed_start`; it fixed 16 of 16 chains under `:outcome` on reps 1, 2, 6
     and 8), or more chains;
   - gaussian PATT under-coverage at r2 = 0.95, which is the posterior, not mixing;
   - `:all` was not run on the gaussian DGP in (A).

## Recommendation (for the user's decision; no default changed)

- **`collapsed_move = :all` is the candidate default for `marginal`.** It is the only variant that
  helps on mixtures, and it gives 1.8–4.2× on the hedonic data at +14–25% time.
- **For `gaussian`,** `:outcome` is better (2.2–2.6× on the gaussian DGP, up to 6× on weak-IV
  hedonic); `:all` would be a simpler single default for both models.
- **Before switching,** one check (about 25 min on 8 processes): `:all` on the gaussian DGP of
  (A), 20 reps, to confirm the unimodal gain and coverage there.
- **Then** re-test `sd_intercept_d = 1` with option D (the plan agreed after 6c), using `:all`.
  Track trapped reps as their own outcome.

## Critique and corrections (2026-11-27, after the write-up)

A fresh-context critic recomputed everything from the CSVs (plan critique, phase gate step 0, added
after this study). The tables above match the CSVs; the interpretation was too strong.

**Mixture trap counts are not significant and not robust:**
- Off vs `:all`, paired: 5 vs 1 discordant reps, exact McNemar p = 0.22.
- Under nearby criteria, off / `:outcome` / `:all`:

  | Criterion | off | `:outcome` | `:all` |
  |---|---|---|---|
  | PATE R-hat > 1.2 | 6 | 8 | 3 |
  | PATE R-hat > 1.1 | 6 | 8 | 5 |
  | Any estimand R-hat > 1.1 | 11 | 8 | 7 |

- Under `:all`, reps 6, 9 and 18 are stuck (PATE R-hat 1.18 / 1.18 / 1.33). They miss the count
  only because their separated share is under the 0.04 cut.
- The trapped sets barely overlap (off ∩ `:all` = {7}), so trapping is mostly chance at the chain
  level, and common random numbers buy little pairing.
- The only near-significant contrast is `:all` vs `:outcome` (8 vs 1 discordant, p = 0.07).
- The "best RMSE" result is noise: paired Δ|bias| is −0.014 ± 0.015.

**Mechanism, alternative explanation:**
- The proposal covariance λ²(n_j Cinv + P_prior)⁻¹ scales the steps of a 518-unit cluster by
  1/√n_j. That cluster has no treated units, so it carries no information on a_1, δ_1, or (under
  `:all`) a_d. That alone can explain why the move holds the trap.
- The claim that `:all` frees the separated cluster's a_d is not shown.
- The escape test is one continuation per arm.
- The delay and J = 1 tests were run on preselected reps, so regression to the mean confounds them.
- The d-sorted state may be a real minor posterior mode, a few percent of the mass. It should be
  weighted correctly, not removed.

**Gaussian DGP:**
- Rep 19 is trapped in every arm: PATE R-hat 1.59 / 1.56 / 1.58, separated share 0.042, and a PATT
  interval width of 1.8. So the trap is not specific to mixtures.
- **PATT 0.65 is not established as the posterior.** Tier 1's identical cell (100 reps) covers
  0.91, with sd(bias) 0.0104 against 0.0166 here, excluding rep 19.
  - The code is unchanged: `bench/coverage.jl` at HEAD reproduces tier-1 gaussian reps 1 and 2 bit
    for bit (posterior mean, width, R-hat, ESS).
  - So the gap comes from these 20 datasets. 20 reps cannot measure coverage, and tier 1's 0.91 is
    the better estimate.
- Open: `effects()` PATT averages over the sample's treated X (src/effects.jl:168–173), which is
  neither the population PATT nor the SATT.

**Gaussian `:all` check** (run after the critique; same data and chain seeds):

| | `:outcome` vs off | `:all` vs off |
|---|---|---|
| Paired ESS ratio, PATE / PATT / PATU (median) | 2.42 / 2.19 / 2.59 | 2.25 / 1.87 / 2.28 |
| Coverage and bias | unchanged | unchanged (\|Δbias\| ≤ 0.002) |
| Rep 19 | still trapped | still trapped |

**Revised conclusions:**
- The unimodal ESS gain stands, for both variants.
- Neither variant has been shown to reduce trapping.
- The `:all` default is not supported by stage 2 alone. Fold the decision into the next coverage
  run, with decision rules stated in advance.

**Replicated trap diagnostics** (`bench/phase4g_trap_repeat.jl`, `bench/phase4g_trap_repeat_summary.md`).
Mixture rep 1, chain 3; 10 continuations per arm, with seeds shared across arms; each move arm
gets a fresh proposal adapted over its first 1000 sweeps.

| Arm | Escape from the trapped state within 6000 sweeps | Entry: still separated over sweeps 1001–2000 (from sweep 25) |
|---|---|---|
| off | 2 / 10 | 3 / 10 |
| `:outcome` | 5 / 10 | 4 / 10 |
| `:all` | 5 / 10 | 4 / 10 |

- All 30 entry continuations pass a separated share of 0.10 at some point.
- Escapes take 600–5500 sweeps.
- **The earlier single-run claim that the move holds trapped chains longer is not supported.** If
  anything, both variants escape more often (5 vs 2 of 10; Fisher p ≈ 0.35).
- No arm changes how often chains enter the trap.
- So the d-sorted state is a metastable region of the base sampler, with residence times of
  thousands of sweeps. Option D neither causes nor cures it. A fix needs a different move (a
  split–merge or label move on d-sorted clusters), or more chains and sweeps. If it is a genuine
  minor mode, it needs correct weighting.

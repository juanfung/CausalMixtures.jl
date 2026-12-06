# Phase 7 stages 3–6 brief: the burn-in hold (F6), and a confirmation run with a 2× M arm

*2026-12-06. Draft for the plan critique (phase gate step 0).*

## Decision so far (the user, after stage 1, `bench/phase7_diag.md`)

- **F6:** spec, critique and implement the burn-in hold as an option, then run a confirmation run.
  The marginal default changes only if the run passes the rules below.
- **Slow mixing:** fold a 2× M arm into the confirmation run. Decide on split–merge after seeing it.
- **Compute over 1 h:** ask first. This brief's run is estimated at about 4.5 h.

## A. F6, the burn-in hold

### What it does

D6 arm 2 is the evidence (`bench/phase7_diag.jl:459–500`). During the first H sweeps of a marginal
chain, hold these at a **one-cluster fit**:
- the shared slopes b, all of them (`D.gidx`): selection γ and the outcome slopes;
- the hierarchical intercept hyperparameters (m, τ²).

Every other step runs as usual: labels, cluster coefficients, Σ, the collapsed move, latents, α
and r. From sweep H + 1 on, the sampler is the standard kernel.

**The one-cluster fit:**
- Start from a copy of the chain's state with every unit in one cluster.
- Run F = 300 sweeps with the label step skipped (the "frozen-label sweep", the same as
  `diag_sweep!(...; labels = false)`).
- Average b, m and τ² over sweeps 101–300.
- Before sweep 1 of the chain, set b, m and τ² to the fit means. Hold them for sweeps 1–H.

**Settings:** H = 500, F = 300, averaging over sweeps 101–300. These are D6's values. Changing them
is out of scope.

### Validity

- The hold changes only sweeps 1–H. Draws from those sweeps are not from the posterior, the same as
  the collapsed move's adaptive sweeps (Phase 6e), and must be discarded as burn-in.
- After sweep H the chain is the unchanged Markov kernel started from some state. So convergence
  and the limiting distribution are unaffected.
- No Geweke run is needed for the hold itself: the harness runs with H = 0.
- Required instead: a test that with H > 0, every sweep after H is bit-identical to
  `marginal_sweep!` from the same state and RNG.

### RNG

- The fit uses `copy(rng)`, a copy of the chain's RNG at the start of the hold. It consumes nothing
  from the chain's stream.
- So the main chain's stream is the same as without the hold. That keeps arms paired by chain seed.
- The held sweeps skip two draws (b and (m, τ²)), so the streams diverge from sweep 1 after all.
  Pairing is by seed and data, not by stream, and this is accepted.
- **[VERIFY]:** whether `copy(rng)` for `Xoshiro` gives an independent-enough stream for a burn-in
  fit. It is only burn-in, so validity does not depend on it.

### Interface

- **New `InputParams` field `burnin_hold::Int`, in sweeps.**
  - Its keyword default is 0 for now. If the confirmation run passes, it becomes 500 for
    `model = "marginal"` and stays 0 for the others.
  - The positional pre-4g and 6e constructors give 0. Validate that it is ≥ 0.
- **Applies to:** `model = "marginal"` only.
  - It holds b if `slopes = :common`. With `slopes = :cluster` there is no shared b.
  - It holds (m, τ²) if `hierarchical = true`.
  - With nothing to hold it does nothing, and no fit is run.
  - For other models it is ignored. Error if it is > 0 for a model without a hold set? To be
    decided by the critic.
- **The sweep counter** is `batch_m + m`, as the collapsed move uses. The hold covers sweeps
  1–H counted over `dpm!` calls, so the continuation pattern works. The fit is computed once, at
  sweep 1, and kept in `state.state_sampler`.
- **Warnings:** extend Phase 6e's `warn_adapting` (in `dpm!`) and `warn_burn_adapt` (in `effects`).
  The threshold becomes max(`collapsed_adapt` if the move is on, `burnin_hold` if the hold is
  active). Keep the messages accurate about which one applies.
- **Src hook:** `marginal_sweep!` gets keywords `labels::Bool = true` and `hold::Bool = false`,
  with defaults bit-identical to today. Add a test of that.

### Tests

- **Defaults:** default path bit-identical; `burnin_hold = 0` changes nothing.
- **During the hold:** b, m and τ² equal the fit for sweeps 1–H, and they move from sweep H + 1.
- **After the hold:** sweeps after H are bit-identical to `marginal_sweep!`.
- **Continuation:** a chain split across `dpm!` calls inside the hold gives the same result as one
  call.
- **No hold set** (`:cluster` with `hierarchical = false`): no fit and no change.
- **Warnings:** they fire at the new threshold.
- **The fit:** it uses `copy(rng)` and leaves the chain's RNG unchanged.

## B. The confirmation run

### Arms

All arms use the current defaults (`collapsed_move = :all`, `sd_intercept_d = 0.5`), with 6d's
settings otherwise: 4 chains, 6000 sweeps, thin 3, the first 25% dropped, and n_g0 = 5.

| Arm | What | Cells |
|---|---|---|
| D | the current default | **6d's arm-D rows reused.** A bit-for-bit check comes first: reps 1–3 of every cell. |
| F | D plus `burnin_hold = 500` | all six 6d cells |
| L | D with M = 12000, thin 6 (2000 saved draws, the first 25% = 3000 sweeps dropped) | the two mixture n = 2000 cells |

The seeds are exactly 6d's (`bench/phase6d.jl`), so the arms are paired by rep and chain seed.

**Reps:**
- mixture n = 2000: all 60 + 40, as 6d;
- the harm cells: mixture 500 r2 0.5 (100), mixture 500 r2 0.95 (150), gaussian 500 r2 0.5 and
  0.95 (100 each), as 6d.
- Trimming the harm cells is a question for the critic.

### Cost

From 6d's per-arm timings (`bench/phase6d.md`):
- arm F on all cells: about 74k CPU-s, about 2.6 h on 8 processes. The fit adds about 1.5%.
- arm L on the n = 2000 cells: about 76k CPU-s, about 2.6 h.
- **Total about 5.2 h,** or about 4.5 h with the harm cells trimmed to 50 reps each. It runs
  overnight, after the user's approval.

### Outcomes

- **Primary:** the stuck rate (PATE or PATU R-hat > 1.1), per cell and arm, as 6d.
- **Secondary:**
  - coverage, bias, RMSE and width (6d's harm rule);
  - an estimate-aware trap count: a chain whose PATE or PATU mean is more than 3 pooled posterior sd
    from the median of the rep's other chains, and whose post-burn-in separated share is > 0.10
    [the critic to confirm the definition];
  - ESS per 1000;
  - time per task.

### Decision rules (stated in advance)

**Make `burnin_hold = 500` the marginal default** if all three hold:
1. Over the two mixture n = 2000 cells pooled (100 reps), the stuck rate falls from D to F. One-sided
   exact McNemar p < 0.05, paired by rep.
2. 6d's harm rule, F against D, over the 6 × 3 cell-estimands: at most one flag, and none on the
   n = 2000 cells.
3. On the n = 2000 cells, coverage under F is not lower than under D by more than one MC se for any
   estimand.

**Split–merge, from arm L** (the critique of stage 1: a partition move gains at most about 2× ESS,
the same as 2× M, at about 1.5× cost):
- **Run-longer guidance suffices** if L's pooled n = 2000 stuck rate is at most half of D's. Then
  document "run longer at n ≥ 2000" (and F, if adopted). Do not spec split–merge now.
- **If L cuts the stuck rate by less than half,** a ≤ 2× ESS move would not suffice either. Report
  it; split–merge stays deferred, and other options get listed.
- Either way, report L's effect on the stage-1 slow reps and on the trapped reps separately.

## Not in scope

- Tuning H, F or the hold set.
- A split–merge implementation.
- The r2 0.5 PATT under-coverage. It is reported, not addressed.
- Gaussian-model changes.

## Stop-and-report triggers

- An arm-D bit-for-bit mismatch.
- More than 2% of tasks fail.
- Any test of section A fails.
- The default path is not bit-identical.

## Plan critique (2026-12-06), as adopted (supersedes the text above where they differ)

**The trap definition (blocker 1).**
- A chain is **trapped** if both hold:
  - its PATE or PATU mean is more than 3 × s_other from the median of the rep's other three chains,
    where s_other = √(mean of the other three chains' within-chain posterior variances);
  - its post-burn-in mean separated share is > 0.10.
- The earlier pooled-sd version can never exceed 2.31.
- Arms F and L record each chain's posterior sd of PATE, PATT and PATU, as well as its mean.
- **D's trap statistics on the n = 2000 cells** come from L's saved draws in sweeps 1501–6000.
  L's sweeps 1–6000 are exactly D's chain: same seed and kernel, and output saving draws no random
  numbers. So the summary must check that the L-derived chain means match 6d's D `chain_means`
  closely; exact equality is not possible, because the thinning differs.

**Rules, revised:**
- **Rule 1 (primary):** pooled over the two n = 2000 cells, the number of reps with a trapped chain
  falls from D to F, with one-sided exact McNemar p < 0.05.
  - Guard: the pooled stuck rate under F is not above D's.
  - Power: D6 saw 8 → 0 estimate-distorting traps, so rule 1 is well powered. The stuck-rate test
    had power of only 0.4–0.8, so it is reported, not ruled on.
- **Rule 2:** 6d's harm rule, unchanged.
- **Rule 3:** dropped. It duplicated rule 2's coverage arm and was noisy.
- **Arm L's split–merge rule:** apply the halving bar only to D's stuck reps without a trapped
  chain (about 21 expected). Report trapped reps separately. L cannot clear persistent traps by
  design.

**The fit, specified as D6 did it.** The confirmation run is the real test of the implemented F6.
- `deepcopy` the state, then put every unit in one cluster. Initialize that cluster's θ as
  `dpm_init` does for J = 1. `prior_dp.J` is used only in `dpm_init`, so the J = 1 priors make no
  difference.
- Give the fit its own `CollapsedAdapt(collapsed_k(p))` and its own `DesignA`. Number its sweeps
  1–F, so that its move adapts, as in D6.
- Leave the chain's labels, latents and adaptation untouched.
- **RNG:** the fit uses `Xoshiro(rand(rng, UInt64))`, one fit per chain, not `copy(rng)`, which
  replays the chain's own numbers. D6 used one fit per rep. Per chain is the natural default; the
  confirmation run tests it.
- Replace the RNG test with a determinism test: same seed, same result.

**The hold set and the interface:**
- The hold applies only with `slopes = :common` and `hierarchical = true`. D6 arm 1, which held
  only (m, τ²), failed, and holding b alone was never tested.
- `burnin_hold > 0` anywhere else throws an `ArgumentError`.
- If adopted, the keyword default is 500 when model = "marginal", `slopes = :common` and
  `hierarchical = true`, and 0 otherwise, in the same way `sigma_scale`'s default depends on
  `model`. It stays 0 until then.
- `test = true` turns the hold off.
- Warn, or reject, when `burnin_hold ≥ collapsed_adapt`: then all of the move's adaptation would
  happen during the hold.
- **No new `StateSampler` field.**
  - During the hold, b lives in `state_theta[*].beta[gidx]` and (m, τ²) in `state_hyper`, and no
    other step writes them.
  - So compute the fit when `batch_m == 0`, and skip `update_global_slopes!` and `update_hyper!`
    while the sweep number is ≤ H. A continued chain keeps skipping them.
- `marginal_sweep!` gets keywords `labels` and `hold`. That is the minimal hook. The Geweke harness
  calls `marginal_sweep!` with the defaults, so it is unaffected.

**Tests to add:**
- the fit leaves the chain's labels, latents and adaptation state unchanged;
- `test = true` turns the hold off;
- the `dpm_chain!` path;
- `ArgumentError` outside `:common` with `hierarchical = true`;
- smoke runs with `ridge_block`, `label_step = :augmented` and `sigma23_step`.

**Run:**
- **The 18-task arm-D check** runs through the F harness with `burnin_hold = 0`, reps 1–3 of every
  cell, and must match 6d bit for bit. This also confirms the default path at bench level.
- **Trim only the gaussian cells,** to 50 reps each. Keep the mixture n = 500 cells at full reps,
  because the harm rule is a veto.
- **Cost:** F about 66.6k CPU-s; L about 62.5k CPU-s at 2 × 31.3k. **About 4.2 h on 8 processes.**
- Time per task is not comparable with 6d, which ran its arms concurrently. It is reported but not
  used.

# Phase 6d brief: the selection-intercept prior and the collapsed move, a factorial coverage run

*2026-11-27. Revised after the plan critique (phase gate step 0); the critique's points are
listed at the end. Needs the user's approval of compute.*

## Question

Two candidate default changes, each tested only partly so far:
- `sd_intercept_d = 1` (Phase 6c, arm HD). It cuts the mixture n = 500 PATT bias by 0.11–0.13,
  and coverage goes 0.75 → 0.94 at r2 = 0.5. At r2 = 0.95 it worsens PATU mixing (R-hat > 1.1 in
  0.31 → 0.50 of reps) and raises the separated share. It is untested on gaussian cells.
- `collapsed_move = :all` (Phase 4g). It gives 2–2.3× effect ESS on unimodal data. It has no
  significant effect on the mixture separation trap: neither entry nor escape changes
  (`bench/phase4g.md`, replicated diagnostics).

Is `:all` safe to adopt for its ESS gain? Does `sd_intercept_d = 1` help without unacceptable
harm, under the chosen move? In particular, does `:all` repair HD's mixing cost at r2 = 0.95?

## Design

**2 × 2 factorial, common random numbers.**

| Arm | `sd_intercept_d` | `collapsed_move` | Source |
|---|---|---|---|
| C | 0.5 (C3) | `:none` | **tier-1 `:hier` rows reused**. C is run only for reps beyond tier 1's 100 and for 3 check reps per cell. |
| D | 0.5 | `:all` | new |
| H | 1 | `:none` | new |
| HD | 1 | `:all` | new |

**Note on arm H:** `sd_intercept_d = 1` changes more than the a_d prior sd.
- It also sets V_m,d = 1, and τ²_d ~ IG(3, 2), so E[τ²_d] goes 0.25 → 1 (`src/dpm_marginal.jl:135–138`).
- It changes the initial a_d draws and the move's prior precision.
- This is the HD arm of 6c, as intended. A weaker τ²_d hyperprior alone is not tested.

**Everything else** is set explicitly:
- `model = "marginal"`, `slopes = :common`, `hierarchical = true`, `sigma_scale = :hier`;
- `collapsed_steps = 1`, `collapsed_adapt = 1000`;
- C3 for everything else (`setup_default_priors(raw; sd_intercept_d = s)`).

**Cells** (all `diagnostic = true`, `iv = 1.0`):

| Scenario | n | r2 | Reps | Role |
|---|---|---|---|---|
| mixture | 500 | 0.5 | 100 | H's main benefit |
| mixture | 500 | 0.95 | **150** | the deciding cell: H's cost, and whether `:all` repairs it |
| mixture | 2000 | 0.95 | 60 | the trap cell |
| mixture | 2000 | 0.5 | 40 | H at larger n (6c had only 4 reps) |
| gaussian | 500 | 0.5 | 100 | H's cost on gaussian data, and the move's ESS |
| gaussian | 500 | 0.95 | 100 | the same, at high r2 |

Gaussian n = 2000 is dropped: its ESS gain is measured (4g: 1.9–2.3×), and the prior matters
little at n = 2000.

**Run settings:** as tier 1. 4 chains × M = 6000, thin = 3 (2000 saved draws per chain), the
first 25% dropped, `effects(...; n_g0 = 5)`.

**Seeds:** exactly `bench/coverage.jl`.
- `cellkey = "$sc|$n|$r2|$iv|hier|$diagnostic"`, with r2 and iv as Float64, so it prints as
  `mixture|500|0.5|1.0|hier|true`.
- `seed = Int(hash((cellkey, rep, 20261126)) % typemax(Int32))`.
- Data: `simulate_selection(n; …, rng = Xoshiro(seed))`.
- Per chain: one `crng = Xoshiro(seed + 1000ch)`, used in order by `dpm_init`, `dpm!` and
  `effects`.
- The seeds do not depend on the arm.

**Harness:** `bench/phase6d.jl`, adapted from `bench/coverage.jl`.
- Resumable, K = 8 single-threaded process shards.
- One row per (cell, rep, arm, estimand), with tier 1's columns, plus:
  - arm, sdd, move;
  - per-chain PATE / PATT / PATU means;
  - per-chain post-burn-in mean separated share;
  - the move's acceptance and λ.

**Order:**
1. **Check tasks first:** arm C on reps 1–3 of every cell, which must match tier 1 bit for bit
   (mean, lo, hi, R-hat, ESS). Any mismatch stops the run.
2. Then n = 500, then n = 2000; rep-major, with arms adjacent.

**Before launch:**
- an independent review of `bench/phase6d.jl` against this brief;
- a 1-rep-per-arm smoke test (M = 600).

**Cost:** about 240k CPU-s, **about 8–8.5 h** on 8 processes, overnight. From tier 1's s/rep:
mixture 500 64–69 s, gaussian 500 67–123 s, mixture 2000 353–407 s; plus about 7% for the move.

## Outcomes (fixed before the run)

- **Primary,** per cell × estimand (PATE / PATT / PATU) × arm:
  - coverage of the population truth (MC se), bias, RMSE, mean width;
  - **stuck rate:** the share of reps with PATE or PATU R-hat > 1.1. This flags every trapped rep
    in 4g, and 1–6% of tier-1 gaussian reps.
- **Secondary:**
  - separated share (median and q90);
  - "trapped" (R-hat > 1.2 and some chain's separated share > 0.10);
  - ESS/1000 (median, and the paired ratio);
  - paired bias differences.
- **Separation is not a harm in itself.** A wider a_d prior puts real posterior mass on separated
  clusters. Harm is judged on bias, RMSE, coverage and the stuck rate.

## Decision rules (stated in advance)

**Order:** decide the move within each sd level (D vs C, HD vs H). Then decide sd within the
chosen move (H vs C, or HD vs D).

**Harm flag** (for any contrast, per cell × estimand), either of:
- the coverage loss is > 0.05 and one-sided exact McNemar p < 0.05; or
- the RMSE ratio is > 1.10 and its paired bootstrap 95% lower bound is > 1.

With 6 × 3 = 18 cell-estimands per contrast, **at most one flag is tolerated**, and it must not
be on the contrast's target cell.

**Make `:all` the default** if, at each sd level, all of these hold:
1. The median paired ESS ratio is ≥ 1.5 in each gaussian cell × estimand.
2. Non-inferiority on stuck rate: over the mixture cells, the pooled paired difference has a
   one-sided 95% upper bound < +0.05.
3. The harm rule is passed.

A significantly lower stuck rate (one-sided p < 0.05) is recorded as a trap benefit but is not
required.

**Make `sd_intercept_d = 1` the default** (within the chosen move) if all of these hold:
1. **The mixture n = 500 PATT bias is reduced:** paired, one-sided p < 0.05, at both r2.
2. **Mixture n = 500 PATT coverage:** ≥ 0.90 in the new arm, and the paired change is ≥ 0, at
   both r2.
3. The harm rule is passed (it covers the gaussian cells).
4. Non-inferiority on stuck rate over the mixture cells, as above, with a margin of +0.05.

**Outcome table** (all four arms are reported in every case):

| Move rule | sd rule | Result |
|---|---|---|
| pass | pass | defaults `:all` and `sd_intercept_d = 1` (HD arm) |
| pass | fail | default `:all` only |
| fail | pass | default `sd_intercept_d = 1` only |
| fail | fail | no change |

If the move passes at one sd level only, it is adopted only together with that sd choice. **In
every case** the write-up is critiqued, and the user decides, before any default changes.

## Not in scope

- No sampler or prior code changes.
- `realistic` mode.
- A weaker τ²_d hyperprior alone.
- The hedonic multi-seed z03 check of `:all` vs `:outcome`, a cheap separate follow-up.

## Stop-and-report triggers

- A bit-for-bit check fails.
- More than 2% of tasks fail.
- A cell's median s/rep is more than 2× the estimate.

## Plan critique (2026-11-27), as adopted

- **Stuck definition:** the 0.10-separated-share part counted HD's own posterior effect as
  "stuck", and the chain-spread part was redundant. Stuck is now R-hat only.
- **Point thresholds:** the "PATT gain ≥ 0.08" threshold had power of about 0.6. It is replaced by
  a paired bias test, plus coverage floors.
- **"+10% RMSE":** this fired by chance on mixture cells (16–30% per cell-estimand). It now needs a
  bootstrap bound, and the number of tolerated flags is stated.
- **Stuck-rate rule:** "not significantly worse" had little power. It is replaced by
  non-inferiority with a margin.
- **Arm C:** it repeated tier 1 at 25% of the cost, so tier 1 is reused, with bit-for-bit checks
  in all 6 cells, first.
- **Seeds and gaussian n = 2000:** the seed formula was incomplete and is now exact. The gaussian
  n = 2000 rationale was wrong, because 4g's datasets differ from tier 1's, so the cell is dropped.
  The compute moves to mixture n = 500 r2 = 0.95, and mixture n = 2000 r2 = 0.5 is added.
- **Arm H:** its V_m / τ²_d side effects are now stated.
- **Rule order:** the move is decided first, then sd, with the outcome table written out.
- **Gate steps:** the harness review, the smoke test, and a critique of the write-up before any
  default change are added.

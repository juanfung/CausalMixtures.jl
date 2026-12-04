# Phase 7 brief: mixing of the marginal sampler on the mixture DGP at n = 2000

*2026-12-04. Revised after the plan critique (phase gate step 0; see the last section). Nothing
here is run or decided yet, except the drafting checks in §1.3.*

## 0. Question

With the current default (Design A, Neal Alg. 8, R2, hierarchical intercepts, `sigma_scale = :hier`,
`collapsed_move = :all`), mixture n = 2000 has PATE or PATU R-hat > 1.1 in 43% (r2 0.95) and 28%
(r2 0.5) of reps (Phase 6d arm D, 4 × 6000 sweeps). The 6d critique split this into two problems:
- **(i) slow mixing:** stuck is mostly an ESS threshold (every stuck rep has min ESS < 40);
- **(ii) the separation trap:** a chain stays in a d-sorted state (Phase 4g). Option D neither
  causes nor cures it.

This phase: **diagnose first**, then choose, specify, implement, validate and test one fix.
No default changes without the user (§6.4).

## 1. What we know

### 1.1 Arm D (current default) at mixture n = 2000, from `bench/phase6d.shard*.csv`

"Trapped": some chain has a mean separated share > 0.10, and PATE or PATU R-hat > 1.2.
"Slow": stuck (R-hat > 1.1) but not trapped.

| Cell | Reps | Trapped (rep: chain) | Slow | OK |
|---|---|---|---|---|
| r2 0.95 | 60 | 13: 3:2, 4:3, 5:1, 6:1, 14:1+2, 20:2, 22:1, 26:4, 27:4, 34:3, 44:4, 45:2, 59:1 | 13: 1, 9, 11, 18, 33, 40, 41, 42, 43, 50, 51, 57, 58 | 34 |
| r2 0.5 | 40 | 1: 7:3 | 10: 2, 5, 8, 13, 15, 17, 23, 28, 33, 36 | 29 |

- 15 of 400 chains are trapped (3.8%).
- Trapped chains have PATE means of 0.95–1.27 or −0.77 to +0.11, against about 0.45 for the
  other chains.
- Slow reps have R-hat 1.10–1.32 with no separated chain. This is problem (i), and it accounts
  for 23 of the 37 stuck reps.

### 1.2 PATT at r2 0.5 is unexplained, and R-hat does not detect it (out of scope)

- Arm D PATT coverage is 0.825 against the population truth and 0.80 against the sample truth.
- In the 29 unstuck reps it is 0.83 / 0.76, with bias −0.08, R-hat ≈ 1.01 and ESS ≈ 450.
- The error sd is 0.139, against a median posterior sd of 0.095, so the intervals are about
  1.5× too narrow.
- `sd_intercept_d = 1` did not fix it at n = 2000.
- So it is not detected as a mixing failure, and its cause is unexplained. Stage 6 reports PATT
  coverage under the fix anyway.

### 1.3 Drafting checks (scratchpad `repro.jl`, `profile.jl`; the critic's `critic7/`; not committed)

**Seeds reproduce 6d bit for bit.** Rep 3 ch 1, rep 3 ch 2 and rep 6 ch 1 (r2 0.95) give chain
PATE means 0.438957, 1.213985 and −0.767620, the 6d `chain_means`.
- Recipe: `ck = "mixture|2000|0.95|1.0|hier|true"`,
  `seed = Int(hash((ck, rep, 20261126)) % typemax(Int32))`, data from `Xoshiro(seed)`, and chain
  `crng = Xoshiro(seed + 1000ch)` used by `dpm_init`, `dpm!` and then `effects`, in that order
  (`bench/phase6d.jl`).
- Julia 1.12.0 (`hash` is version-specific).
- A chain of 6000 sweeps takes 43–51 s with 3 processes. I budget 10 ms per sweep at n = 2000,
  on 8 processes.

**The phase forms early from any start.**
- The separated share is > 0.10 at sweep 3 (J = 20 start). From J = 1 it reaches 0.98, with
  τ²_d ≈ 10, by sweep 30; that chain left within 500 sweeps.
- τ² starts at its hyperprior mean (`src/dpm_init.jl:187`), so this is not a hyper-initialization
  problem.
- About 96% of chains leave within ~500–1500 sweeps. Trapped chains are the slow tail of this
  early transient.

**The trapped state is an inflated selection index plus a d-sorted partition.**
The shared probit slopes are γ = b_d; ‖·‖ is the norm.

| Chain | τ²_d (block medians) | ‖γ‖ | Bedrooms slope | α | Clusters ≥ 40 units | a_d range |
|---|---|---|---|---|---|---|
| rep 3 ch 1 (untrapped) | 2.6, then 0.29–0.36 | 0.83 | 0.06 | 0.29 | 3, aligned with the types | −1.2 to 0.7 |
| rep 3 ch 2 (trapped) | 6–19 | 1.54–1.84 | +1.25 | 1.98 | 8 | −9.2 to +3.5 |
| rep 6 ch 1 (trapped) | 15–70 | 2.1–3.3 | −2.82 | 1.95 | 6 | −12.1 to +6.0 |

So the whole selection index (a_d·, γ and τ_d) is inflated, not one cluster.
- **Mechanism (to confirm in D1):** quasi-separation favours a large index scale.
- Given d*, the data-augmentation updates of γ (step iii) and a_d hold that scale. The
  collapsed move does not move γ.

**Scale-path profile at fixed partition (`profile.jl`).** At a chain's end state, scale
(a_d·, m_d, γ, τ_d) by e^ε, with the L-integrated log target plus the Jacobian (K + p + 3)ε
(F3). Relative to ε = 0:

| ε | −1.25 | −0.5 | −0.25 | +0.25 | +0.5 |
|---|---|---|---|---|---|
| rep 6 ch 1 (trapped) | −256 | −51 | −16 | −5 | −38 |
| rep 3 ch 1 (untrapped) | −205 | −53 | −15 | −21 | −99 |

- Given its partition, the trapped state sits at its own scale optimum.
- Shrinking to the untrapped scale (‖γ‖ 2.9 → 0.84, ε ≈ −1.24) costs about 255 nats.
- **So a pure scale move cannot escape. The partition and the index scale must change
  together.** This is one state; D5 extends it to 15.

### 1.4 Why the current moves cannot leave it

- **R2 (Alg. 8) moves one unit at a time.** A treated unit cannot join a cluster whose a_d is −9
  at an inflated γ.
- **γ moves only by data augmentation.** It is a slow walk given the truncated d*.
- **The collapsed move's step size is wrong in prior-only directions.** Its proposal covariance is
  `λ²(n_j Cinv + P_prior)⁻¹` (`src/collapsed_move.jl:210`), with one `Cinv` averaged over all
  clusters. A cluster with no treated units still gets steps of order 1/√n_j in (a_1, δ_1),
  which are prior-only directions.

## 2. Stage 1: diagnosis (8.9 CPU-h, ≈ 1.1 h wall on 8 processes; ask the user)

All scripts are `bench/phase7_diag_*.jl`. They reproduce 6d arm D chains exactly (§1.3), with
`sd_intercept_d = 0.5`, `collapsed_move = :all`, `collapsed_adapt = 1000` and thin 3. The machine
may be shared, so the wall times are lower bounds.

**Trace per saved draw:**
- the separated share; k and k_≥5%;
- (m, τ²), r and α;
- ‖γ‖ and **each probit slope**;
- **the L-integrated log joint**:
  log π = log CRP(c | α) + Σ_j log f(φ_j) + Σ_i log ℓ_i + the priors of b, (m, τ²), r and α;
- per-draw PATE, PATT and PATU, from one `effects` call after the run, as in 6d;
- for every cluster with n_j ≥ 0.05n: n_j, treated share, (a_d, a_1, a_0) and δ;
- labels every 15 sweeps.

The log joint and the labels need no RNG. Any extra `effects` call must use its own RNG
(`Xoshiro(seed + 1000ch + 99)`), so that the replay stays bit for bit. Check that `latent_thin`
does not change the stream: the replayed chain means must equal 6d's.

**Trap indicator T_t (pre-stated):**
- enter when the separated share is > 0.10 for 100 consecutive sweeps;
- exit when it is < 0.03 for 100 consecutive sweeps.

The secondary order parameters are log τ²_d and ‖γ‖. Report how often T_t agrees with
"τ²_d > 4 or ‖γ‖ > 1.3". If they disagree on more than 10% of chain-time, use the union and say so.

| ID | Experiment | Data | Measures | CPU-h |
|---|---|---|---|---|
| D1 | **Trace replay**, 6000 sweeps | the 14 trapped reps, the 23 slow reps, and 10 OK reps (r2 0.95 reps 2, 7, 8, 10, 12; r2 0.5 reps 1, 3, 9, 14, 37), 4 chains each = 188 chains | bit-for-bit check (stop if any chain differs); the **escape time** of every chain from the initial phase (all start in T); **entries** into T after sweep 1000; integrated autocorrelation times (IAT) of PATE, PATU, k_≥5%, log τ²_d, ‖γ‖, α and log π | 3.1 |
| D2 | **Frozen partition.** From D1's final state of chain 1, continue 6000 sweeps (a) full and (b) with labels frozen: the sweep without step (i), everything else kept. Same seed in both | the 23 slow reps and the 10 OK reps | ESS/1000 and IAT of PATE and PATU; ρ = ESS_frozen / ESS_full | 1.1 |
| D3 | *Only if D1 shows ≥ 3 post-burn-in entries.* Continue every chain of the reps with entries for 12,000 sweeps from its D1 end state (proposal frozen) | ≤ 14 reps × 4 chains | escape and entry counts and times; k_TU and k_UT | ≤ 1.9 |
| D5 | **Scale-path profile** as in §1.3, at 20 states per trapped chain. Also the profile with each cluster's a_d re-optimized at every ε. Then a **joint reset** (non-invariant, diagnostic only): set γ and (m, τ²) to an untrapped chain's posterior means, re-fit each cluster's a_d given the new γ, redraw every unit's L, **hold** (γ, m, τ²) for 200 sweeps, then release for 2800 | the 15 trapped chains | the barrier along ε, with and without re-fitting; whether the reset chains stay out of T | 0.2 |
| D6 | **Burn-in holds**, with fresh chain seeds `seed + 1000ch + 777` in every arm, so that preselection does not regress to the mean. Arms: (0) default; (1) hold (m, τ²) at the hyperprior means for sweeps 1–500; (2) hold b and (m, τ²) at a one-cluster fit for sweeps 1–500. The fit is 300 sweeps of the D2 frozen-label sweep at J = 1, posterior means. Burn-in sweeps are already non-invariant and discarded | the 14 trapped reps × 4 chains × 3 arms × 6000 | chains in T after sweep 1500, per arm | 2.8 |

Totals:
- without D3: 7.0 CPU-h ≈ 0.9 h wall;
- with D3: 8.9 CPU-h ≈ 1.1 h;
- reduced (no D6, D1 on the trapped and slow reps only): 3.9 CPU-h ≈ 0.5 h.

**Decision rules (pre-stated):**

- **R1, (i) vs (ii):** count stuck reps as trapped or slow, using T_t from D1 (some chain in T for
  more than 20% of its post-burn-in sweeps = trapped). If slow reps are at least 40% of stuck reps,
  (i) is a co-primary target. 23 of 37 is expected.
- **R2, cause of (i), from D2:**
  - median ρ ≥ 3 over the slow reps: the partition is the bottleneck;
  - median ρ ≤ 1.5: the bottleneck is inside the partition (θ ↔ L, prior-only directions), so
    F2 is the candidate, then option C;
  - in between: both.
- **R3, is T re-entered from equilibrium (a genuine minor mode, G)?**
  - G is detected if D1 shows ≥ 3 entries into T after sweep 1000, each lasting ≥ 500 sweeps,
    over its ~0.87M post-burn-in sweeps of untrapped chains. Then run D3 and estimate the mass
    π_T ≈ k_UT / (k_UT + k_TU) **[VERIFY]**: the two-state approximation needs fast mixing within
    each state.
  - With fewer entries, "artifact" and "unresolved" lead to the same action. Do not claim a mass
    bound: k_TU for the slow subset is unknown, so it has no power.
  - Also report D1's escape-time distribution from the initial phase. Plot log-survival against
    sweep. A fast majority plus a slow tail means heterogeneous escape rates. Then any single
    k_TU, including 4g's 1.2·10⁻⁴ from one chain, is not representative.
- **R5, from D5:**
  - barrier > 20 nats along the re-fitted scale path in ≥ 2/3 of states: the partition and the
    scale lock each other, and a move must change both (F1-s, or F5);
  - the joint reset staying out of T in ≥ 2/3 of chains says escape is reachable once the scale
    is moved together with the partition. That supports F1-s.
- **R6, from D6:** valid only if arm (0) has ≥ 6 chains in T (of 56); otherwise inconclusive.
  If arm (1) or (2) has ≤ 1/3 of arm (0)'s count, that hold is a cheap burn-in remedy (F6).

## 3. Stage 2: choose

| Diagnosis | Action |
|---|---|
| R3 = G | **Stop and report before implementing.** The PATE posterior has a minor mode under the model, so this is a model question (§6.4): the τ²_d hyperprior or the a_d and γ priors. F6 would not weight the mode (it is still valid, it just avoids the mode); F1-s or F5 would. |
| Not G, and R6 passes | **F6 first:** cheapest, burn-in only. Then F2 if R2 says within-partition. F1-s is the fallback if F6 fails stage 6. |
| Not G, and R6 fails | F1-s (with F2). F5 if F1-s's smoke test fails (§7). |
| R2: partition bottleneck for (i) | Add F1-s for (i) too. |
| D1: b or τ² alone, not the partition, holds chains in T | **Stop and re-plan** (§7). |

## 4. Candidate fixes, ranked (the ranking depends on §3)

**Notation:**
- The state after step (iv'') is x = (c, φ_{1:K}, b, α, m, τ², r, L).
- Under `:common`, φ_j = (a_j, δ_j, η_j) with a_j = (a_dj, a_1j, a_0j), Σ_j = [1 δ'; δ Ω+δδ'],
  Ω = LL', and L = [e^{η1} 0; η2 e^{η3}], with log-Jacobian log 4 + 3η1 + 2η3 (confirmed).
- The target with L integrated out (as the collapsed move's):

  π ∝ α^K Π_j Γ(n_j) · Π_j f(φ_j) · Π_i ℓ_i(φ_{c_i}, b) · p(b) p(m, τ²) p(r) p(α)

  where f(φ) = N(a | m, T) N(δ | c_δ, Ω/Ψ11) IW₂(Ω | ρ, Ψ_22.1) · J(η) is normalized, and ℓ_i is
  `obs_loglik` on the full β including b.
- **Every move ends by redrawing L for the touched units** from p(L | φ, b, y, d)
  (`collapsed_redraw!`), whether or not it was accepted. For a move that changes b, that is all
  units.
- **Validity** is the collapsed-move argument (`src/collapsed_move.jl` header): an MH kernel on
  the L-marginal, then an exact draw of L | rest. See also van Dyk & Jiao (2015) on MH inside PCG.
- Place every new move after (iv'') and before (v). Nothing may condition on the old L of a
  touched unit.

### F6. Burn-in hold (first, if not G and R6 passes)

- Hold whichever of D6's arms passes during sweeps 1–500, then release.
- These sweeps sit inside the `collapsed_adapt` window, which is already non-invariant and
  discarded (`dpm!` and `effects` warn), so no validity argument is needed.
- It must never run after burn-in: assert `sweep ≤ collapsed_adapt`.
- **Option:** `burnin_hold = :none | :hyper | :index`.
- **Cost:** a 300-sweep J = 1 fit for arm (2) (≈ 3 s at n = 2000).
- **Risk:** low.
- **Limit:** it prevents the phase from forming; it does not weight a genuine mode (§3).

### F1-s. Observed-scale reallocate / split / merge, with an optional index-scale factor (the valid fix)

This follows the structure of Jain & Neal (2007): restricted scans from a launch state, then a
final scan whose density is computable. In our version:
- the scans score units by ℓ_i, not by their complete data;
- the final scan's parameter draws use t independence proposals;
- there is a K-preserving **reallocation** proposal, which is **not** in Jain & Neal (they split if
  c_i = c_j and merge otherwise) **[VERIFY]**;
- there is an optional joint **selection-index scale factor**, because §1.3 shows that the
  partition and γ lock each other.

**Pair selection:**
- Draw i uniformly from 1..n, then j uniformly from {k : d_k ≠ d_i}.
- This depends only on the data (a Tierney mixture of kernels).
- Let A = c_i, B = c_j, U = S_A ∪ S_B and U′ = U \ {i, j}.

**Launch** (depends only on U, i, j, (b, m, τ², r) and fresh randomness, never on x's allocation
within U or on φ_A, φ_B):
- Random ½–½ allocation of U′.
- φ^L_A and φ^L_B: Newton from the pooled-U mode. Newton must be deterministic given U and the
  fixed quantities (confirmed by the critic).
- t = 3 intermediate scans. Each takes **one** Newton step per side, then reallocates U′ in
  increasing index order with P(c_k = c) ∝ n_{−k,c} ℓ_k(φ_c, b). These scans need not be
  invariant.

**Final scan from (c^L, φ^L):**
- Draw φ*_c ~ q_c = t₄(μ̂_c, 1.2² Ĥ_c⁻¹) at the side's converged mode, for c = A, B.
- Allocate U′ in order with P(c*_k = c) = n_{−k,c} ℓ_k(φ*_c) / Σ_{c′} n_{−k,c′} ℓ_k(φ*_{c′}).
  Here n_{−k,c} counts the labels already set in this scan for earlier units and the **launch
  labels for units not yet processed**.
- log q(x* | L) = Σ_c log q_c(φ*_c) + Σ_k log P(c*_k).
- **q(x | L)** is the same expression with x's φ and labels as forced choices: earlier units carry
  x's labels, later units carry launch labels (Jain & Neal 2007, eqs. 13–16).

**Proposal types and ratios:** when c_i ≠ c_j, propose reallocation with probability p_r and
merge with probability 1 − p_r. When c_i = c_j, always propose a split.

- **Reallocation:**

  log R = Σ_{c∈{A,B}} [log Γ(n*_c) − log Γ(n_c) + log f(φ*_c) − log f(φ_c)]
        + Σ_{k∈U} [log ℓ_k(φ*_{c*_k}) − log ℓ_k(φ_{c_k})] + log q(x | L) − log q(x* | L).

  The move preserves U, the labels outside U and the anchors, so the same (i, j) and the same
  launch distribution apply from x* **[VERIFY]**. No move-type term is needed: it is p_r both
  ways.

- **Merge** (φ*_U ~ q_U, a t at the pooled-U mode, with no launch):

  log R = −log α + log Γ(n_U) − log Γ(n_A) − log Γ(n_B) + log f(φ*_U) − log f(φ_A) − log f(φ_B)
        + Σ_{k∈U} [log ℓ_k(φ*_U) − log ℓ_k(φ_{c_k})] + log q_split(x | L) − log q_U(φ*_U)
        **− log(1 − p_r)**.

- **Split:** the reciprocal, including **+ log(1 − p_r)**.

- **Dimension change:** each direction draws all of its new φ from a full density, so the
  Jacobian is 1. But f must be the **normalized** prior density (normal and IW₂ constants plus
  J(η)) **[VERIFY]**. Reallocation needs none of this, so it is implemented first (F1a), then
  split/merge (F1b).

**Index-scale factor (F1-s), the default variant if R5 says the partition and the scale lock each
other:**
- In the same proposal, draw ε ~ N(0, s_ε²), with s_ε = 0.5.
- Map the global selection index by T_ε: every cluster's a_d, m_d, γ and τ_d are multiplied by
  e^ε. The launch and the final scan run at the scaled values.
- Add the log-Jacobian (K + p + 3)ε, with p = dim γ and τ²_d as the coordinate **[VERIFY]**.
- Add the change in p(γ), p(m_d) and p(τ²_d), and ℓ over **all n** units, because γ is shared:
  ≈ 60 µs.
- ε's density cancels, because the reverse uses −ε. Then redraw L for every unit.
- This replaces "b fixed" in F1. With b fixed, a reallocation at ‖γ‖ ≈ 3 is likely rejected
  (§1.3).

**Interactions:**
- **β^c** is explicit at this point of the sweep: step (i) integrates it and step (ii) redraws it,
  so no PCG ordering is broken. New clusters get `full_beta(D, a*, b)`.
- **Σ_j** is moved through (δ, η). σ23 (Ω₁₂) is prior-only; check the IS ESS of q_c in that
  direction, and drawing it from the prior is an allowed variant.
- **Held fixed:** the outcome slopes, (m, τ²_1, τ²_0), r and α. Steps (vi)–(viii) update them
  later in the sweep.
- **Bookkeeping:** `rebuild_members!`, `compact_components!`, free slots.
- **Scope:** `:common` only; throw an error under `:cluster`.

**Cost (measured by the critic):**
- `obs_loglik` on 1500 units takes 47 µs; an 8-dimensional central-difference Hessian takes
  6.2 ms.
- A Newton fit takes ~20–40 ms, so one attempt is ~100 ms ≈ 10 sweeps.
- **First implement an analytic gradient and Hessian** of ℓ in φ (unit-tested against
  `num_hessian`). Expected ≥ 5× faster **[VERIFY by timing]**.
- **Attempt rate:** one attempt every 20 sweeps with central differences, or one every 4 with
  analytic derivatives. Either keeps the overhead ≤ +50%. That still gives ≥ 300 attempts per
  6000-sweep chain.

**Risk:** high, about 600 lines. The ratio bookkeeping, the launch independence and the move-type
terms are the classic failure points.

### F2. Arm-aware preconditioning plus an exact draw for empty arms (cheap companion)

**(a) Preconditioner:** S_j = λ²(n_j1 C₁ + n_j0 C₀ + P_prior,j)⁻¹.
- C₁ and C₀ are per-treated-unit and per-control-unit Hessians, averaged during adaptation only.
- n_j1 and n_j0 are fixed during the move, so the proposal is symmetric (confirmed).

**(b) Empty arm:** if n_j1 = 0, draw
- a_1j ~ N(m_1, τ²_1), and
- δ_1j | δ_0j, Ω_j ~ N(c_1 + (Ω₁₂/Ω₂₂)(δ_0j − c_0), (Ω₁₁ − Ω₁₂²/Ω₂₂)/Ψ11) (confirmed);
- the mirror image when n_j0 = 0.

This is valid (confirmed): with Ω fixed, the controls' ℓ involves only s33 = Ω₂₂ + δ0² and
s13 = δ0. Then redraw the members' L.

**Effect:** it removes the prior-only slow walk. It does not move partitions.

**Cost and risk:** negligible, about 80 lines.

### F3. Collapsed scale move alone (demoted)

- The hierarchical version, on (τ_l, a_l·) with log-Jacobian (K + 2)ε (confirmed), and the
  index version on (a_d·, m_d, γ, τ_d) with (K + p + 3)ε, are both valid and cheap.
- §1.3 shows a 50–255 nat barrier at fixed partition, so F3 alone is not expected to escape.
- Keep it only as F1-s's scale factor, or as a standalone move if D5 finds no barrier in
  ≥ 2/3 of states (not expected).

### F4. Longer runs or more chains (the comparator; no code)

- The escape-rate distribution is unknown: 4g's 1.2·10⁻⁴ per sweep comes from one chain, and
  6d's 3.8% still-trapped share does not fit a single exponential rate.
- So the gain from longer runs is read from D1's survival curve, not assumed.
- Under G it weights the mode correctly only if chains cross often.
- Stage 6 uses it as the equal-time arm.

### F5. Parallel tempering (last resort)

- It needs tempered versions of every step: the R2 score, the β^c and Σ conjugate updates
  (df ρ + βn_j), the latent draws, and the collapsed move.
- The ladder grows with n.
- The cost is ×6–10 and the risk is high.
- Consider it only if F1-s fails its smoke test or stage 6. Validity is standard (Geyer 1991,
  from memory).

### Option C and a collapsed subset label step

- **C** (ASIS for θ ↔ L) addresses (i) inside a partition. Consider it if R2 says
  within-partition and F2 fails stage 6.
- **A collapsed label step for a subset of units** is subsumed by F1-s's restricted scan.
- **B** stays on the roadmap.

## 5. Stages 3–8 (phase gate §8)

| Stage | Content | CPU-h / wall on 8 |
|---|---|---|
| 3. Spec | `docs/briefs/phase7_spec.md` for the chosen fix(es). The implementer re-derives every **[VERIFY]**: the reallocation validity, the normalized f, the (K + p + 3)ε Jacobian, the move-type terms, and the two-state mass formula. Stop if the code contradicts the spec. | — |
| 4. Implement + tests | `src/burnin_hold.jl` (F6), edits to `src/collapsed_move.jl` (F2), `src/split_merge.jl` (F1-s). All off by default. One implementer. **Smoke test** on rep 6 ch 1: acceptance per proposal type, overhead, and whether it leaves T. | < 0.2 |
| 5. Geweke | `test/GewekeHarness.jl`: add the move(s) to the harness's own `sweep!` and to the move-first rotation; otherwise they are never tested. New statistics, each also squared: co-clustering of units 1 and 2, the number of pure clusters, and ‖γ‖². log τ²_d and k are already there (`GewekeHarness.jl:95`). n = 20 makes pure clusters common, so the targeted path is exercised. Runs: marginal `:common :all` + the fix (hier, 500k); `hierarchical = false` (200k); + F2 (200k). F6 needs no Geweke (burn-in only); test its assert instead. Pass rule as 6f. **Planted bugs**, each argued invalid first: P1 drop q(x \| L)/q(x* \| L); P2 drop the log Γ(n) terms; P3 choose i only from separated clusters; P4 launch from the current φ_A, φ_B; **P5 drop the ±log(1 − p_r) move-type terms**; P6 drop the (K + p + 3)ε Jacobian. Not "skip the L redraw" (4g: it fails only weakly). | ≈ 4.5 CPU-h; ≈ 1 h wall: **ask** |
| 6. Mixing study | Arm F = D + fix vs arm D. Same data and chain seeds; reuse 6d's D rows after a bit-for-bit check of 3 reps per cell. Cells: mixture 2000 r2 0.95 (60) and r2 0.5 (40). Harm cells: gaussian 500 r2 0.95 (100) and mixture 500 r2 0.95 (150). Plus an equal-time arm D-long (M scaled by F's time ratio) on the 37 trapped and slow reps, with fresh seeds for both F and D-long. | ≈ 20 CPU-h; ≈ 2.5 h wall: **ask** |
| 7. Review | Fresh-context review of the diff against the spec, with CONFIRMED / PLAUSIBLE / UNSURE findings and file:line. Critique the stage 6 write-up before any default proposal. | — |
| 8. Write-up | `bench/phase7.md`, the handoff and plan rows. Stop and report. | — |

**Unit tests (stage 4), against brute force:**
1. The restricted-scan allocation probabilities equal normalized n_{−k,c} exp(`obs_loglik`).
2. **Reversibility identity:** log R(x→x*) = −log R(x*→x) to 1e-10, for a fixed launch and each
   proposal type. This cannot catch a missing move-type term (P5), so also add test 7.
3. log f equals the sum of `Distributions` logpdfs plus J(η). Monte Carlo moments of prior draws
   mapped to φ match f.
4. log q_c equals `MvTDist` logpdf. The IS ESS of q_c against the side's exact conditional is
   > 20% on a 300-unit cluster.
5. The analytic gradient and Hessian of ℓ match `num_hessian` to 1e-5 relative error.
6. F2(b): the empty-arm draw matches brute force from 10⁵ prior draws.
7. **Tiny exact check:** n = 4, Σ common and fixed, φ = intercepts, γ fixed. The partition
   posterior (15 partitions) from 3-D quadrature against 2·10⁵ iterations of move + RW intercept
   updates; χ² p > 0.001. This catches move-type and α errors.
8. F6: the hold never acts after `collapsed_adapt`.
9. The existing suite stays green, apart from the known `test_auto_scale.jl:53` failure.

**Stage 6 rules (pre-stated; pooled over the two mixture 2000 cells, 100 reps, paired by rep):**
1. **Primary:** the trapped rate falls, with one-sided exact McNemar p < 0.05.
   - **Power:** in 4g the trapped sets of different arms barely overlapped, so most pairs are
     discordant. A halving (14 → 7) then gives p ≈ 0.12. Only a cut of about 2/3 or more passes.
   - We accept this: a fix that only halves the trap rate is not worth a default change.
2. **Secondary:** the stuck rate (PATE or PATU R-hat > 1.1) falls by ≥ 10 points (baseline
   37/100), with p < 0.05. This is required if R2 said "partition"; otherwise it is reported.
3. **Efficiency:** the median paired ratio of ESS per second of min(PATE, PATU) is ≥ 1.0 in each
   mixture 2000 cell and ≥ 0.8 in the gaussian harm cell.
4. **Harm:** in each harm cell, no coverage drop > 0.05 (paired), and the upper 95% bootstrap bound
   of the RMSE ratio is < 1.2 for PATE, PATT and PATU.
5. **Same target:** in reps unstuck in both arms, the median |Δ posterior mean| is < 0.2 posterior
   sd. If not, suspect a bug and stop.
6. **Equal time:** on the 37 reps, F has no more trapped + stuck reps than D-long.
7. **Reported, no rule:** PATT coverage in mixture 2000 r2 0.5 (§1.2).

**Outcome:** a pass on 1 and 3–6 makes the fix a default candidate, for the user to decide.

**Total compute:** diagnosis 8.9 + Geweke 4.5 + mixing 20 ≈ **33 CPU-h ≈ 4.6 h wall on 8
processes**, more if the machine is shared. F6 alone needs no long Geweke, which saves ~1 h.
Each block over 1 h needs the user's approval (§6.4).

## 6. Out of scope

- **Prior or model changes:** the τ²_d hyperprior, the a_d and γ priors, `sd_intercept_d = 1`.
  Under G these become the user's question.
- **Mixture n = 2000 r2 0.5 PATT coverage** (§1.2): unexplained and not a detected mixing failure.
  Reported in stage 6 only.
- The gaussian-model default (Phase 6f), `label_step = :augmented`, F1-s under `slopes = :cluster`,
  coverage tiers 2–4, option B.
- Changing `collapsed_move` defaults or the adaptation window.

## 7. Stop-and-report triggers

- The D1 replay is not bit for bit with 6d.
- R3 = G.
- D1 shows that b or τ² alone, not the partition, holds chains in T: re-plan.
- D2 puts (i) inside the partition while F2 is not chosen: re-plan, with C.
- A [VERIFY] re-derivation disagrees with this brief.
- In F1-s's smoke test on rep 6 ch 1, fewer than 1% of attempts are accepted.
- F1-s's overhead exceeds 2× per sweep at the defaults.
- Geweke fails after one fix attempt, or a planted bug passes.
- Stage 6 rule 5 fails.
- Compute exceeds an estimate by > 50%.
- The code contradicts the spec.

## 8. Literature (verified = checked on the web on 2026-12-04)

- **Jain & Neal (2004)**, conjugate split–merge, *JCGS* 13:158–182: verified (citation and
  abstract; the author's page, glizen.com/radfordneal).
- **Jain & Neal (2007)**, nonconjugate split–merge, *Bayesian Analysis* 2(3):445–472: verified.
  I read TR 0507 (2005), §4.1–4.5:
  - the launch states;
  - conditional conjugacy needed only for the final scan, so the proposal density can be
    computed, with intermediate scans allowed to be any update;
  - the MH ratio eqs. (4)–(16);
  - validity as a two-stage random MH (Tierney 1994).

  Our t-proposal draws, the reallocation type and the scale factor are **ours** **[VERIFY]**.
- **Dahl (2003)**, Tech. Rep. 1086, U. Wisconsin: the citation is verified, the full text was not
  reached. **Dahl & Newcomb**, *J. Stat. Comput. Simul.* (online 2021, print 2022), and the R
  package `sams`: verified. Both are for conjugate models.
- **Yu & Meng (2011)**, ASIS, *JCGS* 20(3):531–570: verified. **van Dyk & Park (2008)**, PCG,
  *JASA* 103:790–796: verified. **van Dyk & Jiao (2015)**, MH within PCG, *JCGS*: citation only.
- **From memory:** Neal (2000), *JCGS* 9:249–265; Tierney (1994); Geyer (1991); the two-state
  rate formula.

## 9. Open questions for the user

1. Approve the diagnosis compute: 8.9 CPU-h (≈ 1.1 h on 8 processes), or 3.9 CPU-h (≈ 0.5 h)
   reduced, without the burn-in holds?
2. If T is a genuine minor mode (G): weight it correctly (F1-s or tempering, slow and costly), or
   revisit the τ²_d and γ priors, which is a model change?
3. If a burn-in hold (F6) prevents the trap and G is not detected: is a burn-in-only remedy
   acceptable as the default fix, without a valid escape move?
4. Is +50% time per sweep acceptable for F1-s, if it is needed?

## Plan critique (2026-12-04), as adopted

A fresh-context critic reviewed the first draft ("ready after fixes"). Changes:

1. **Shared probit slopes (blocker).**
   - The trapped phase includes an inflated γ (‖γ‖ 1.5–3.3 vs 0.83).
   - D1 now traces γ and the L-integrated log joint.
   - D5 profiles the joint index scale (a_d·, m_d, γ, τ_d) and resets all of them together.
   - F1 gained the index-scale factor (F1-s) in place of "b fixed".
   - A drafting check (§1.3) found a 50–255 nat barrier along the pure scale path at fixed
     partition, so F3 alone was demoted.
2. **D3 is now conditional** on D1 showing entries.
   - k_TU = 1.2·10⁻⁴ is no longer assumed, and the mass bound under "artifact" was dropped.
   - D1 reports the escape-time distribution. F4's figures were removed.
3. **D4 and R4 were dropped.**
4. **D5's reset** now moves a_d·, γ and (m, τ²) together, redraws L, and holds them for 200 sweeps.
5. **Move-type terms (blocker):** ∓log(1 − p_r) were added to the merge and split ratios, with
   planted bug P5 and exact test 7.
6. **F1 cost** uses measured timings: analytic derivatives come first, and the attempt rate is
   stated.
7. **[VERIFY] items:** confirmed items are marked as such. The reallocation is not cited to Jain &
   Neal §4.4. The forced-choice q states the launch labels for unprocessed units. log τ²_d is
   already a Geweke statistic.
8. **r2 0.5 PATT:** relabelled "unexplained, not detected by R-hat", with the correct numbers. It
   is reported in stage 6.
9. **Initialization:** the phase forms within ~30 sweeps from any start. D6 adds a hold of b and
   (m, τ²) at a one-cluster fit, and R6 has a minimum count. F6 under G "does not weight the
   mode", rather than being invalid. F6 is now ranked first when G is not detected.
10. **Stage 6 rule 1's power** is stated.
11. **Compute** is given in CPU-h and wall-h, with a shared-machine caveat. New stop triggers were
    added (the smoke-test acceptance, and "b or τ² holds the trap"), along with the RNG rule for
    extra `effects` calls.

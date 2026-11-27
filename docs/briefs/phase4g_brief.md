# Phase 4g brief, stage 1: option D, a collapsed observed-data move

*Coordinator brief, 2026-11-27. Self-contained. Stage 1 = implementation, unit tests, Geweke, planted
bugs, a timing/mixing smoke test. The full mixing study (stage 2) is long compute and is NOT part of
this brief.*

## 0. Ground rules

- Repo `/Users/jandk/Documents/jff/CausalMixtures.jl`, branch `sampler-rewrite`. Julia 1.12,
  `julia --project=.`. Python only via `uv run` (never bare `python`). **Never push.**
- Small commits, each with its tests; end every commit message with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Explicit seeded `rng` everywhere. Don't change any existing default or any existing step's math. The
  new move is **off by default**.
- If the code contradicts this spec, or a formula marked **[VERIFY]** does not check out, **stop and
  report** rather than improvise.
- Read first: `src/dpm_marginal.jl` (sweep, `DesignA`, `sync_hyper!`, `r2_draw`, `update_marginal_sigmas!`),
  `src/observed_data.jl` (`obs_loglik`), `src/ridge_block.jl` (`RidgePrior`, `sigma_delta_omega`,
  `sigma_from_delta_omega`), `src/dpm_gaussian.jl` and the gaussian update it calls,
  `src/sampler_functions.jl` (`update_latent!`, `sigma_R`), `src/gibbsinput.jl` (`InputParams`),
  `test/GewekeHarness.jl`, `bench/geweke.jl`, and the write-ups `bench/phase4e.md`, `bench/phase4f.md`,
  `bench/phase5b.md`.

## 1. Why

Mixing on mixture data is poor even with a strong instrument: in tier 1, R-hat > 1.1 in 42–93% of
PATE/PATU replications. Phase 4f showed the slow coupling is θ ↔ (d*, y_miss), the classic
data-augmentation slowdown: given the latent data, the cluster intercepts and σ_1k = Cov(v, u_k) are
nearly uncorrelated, but in the observed-data posterior they lie on a ridge. A move that updates them
with the latent data integrated out, then redraws the latent data, should break the coupling.

## 2. The move (per occupied cluster j)

**Parameterization** (σ11 = 1, as in `src/ridge_block.jl`): Σ_j = [1 δ'; δ Ω + δδ'], with
δ = (σ12, σ13) and Ω = Var(y1, y0 | d*). The map Σ ↔ (δ, Ω) has Jacobian 1.

**Block** θ_j:
- `collapsed_move = :outcome`: θ_j = (a_1j, a_0j, δ_1j, δ_0j), the two outcome intercepts and δ_j;
- `collapsed_move = :all`: also the selection intercept a_dj (5-dim).

Here "intercept" is the coefficient of the intercept column in the full β (`state_theta[j].beta`).
Under `slopes = :common` these are entries of β^c_j (`D.cidx`); under `slopes = :cluster` they are the
intercept entries of γ_j, β1_j, β0_j. If the design has no intercept column, throw an ArgumentError when
the move is on. **Held fixed:** Ω_j, all slopes (b under `:common`, the cluster slopes under `:cluster`),
a_dj when not in the block, the labels, α, the hyperparameters (m, τ²), r, and every other cluster.

**Target** (log, up to a constant), on the sampler's data (`input.data.X`, `W`, `y.a`, `d`):

    log π(θ_j) = log p_int(intercepts in θ_j | other coefficients of cluster j)
               + log N(δ_j | c, Ω_j / Ψ11)
               + Σ_{i ∈ S_j} obs_loglik_i(β_j(θ_j), Σ_j(δ_j, Ω_j))

- p_int is the conditional of the block's intercepts given cluster j's other β^c entries under the
  current β^c prior N(D.mu_c, D.Vc). Call `sync_hyper!` first so that it reflects (m, τ²) when
  `hierarchical = true`. Under C3, V_c is diagonal, so the conditional equals the marginal, but code the
  general conditional, or assert diagonality and say so. Under `gaussian`, use the full-β prior
  `prior_beta` (mu, Vcov) conditional on the slopes.
- The δ | Ω prior uses `RidgePrior(PriorSigma(rho, sigma_R(state, input)))`, the learned R under
  `sigma_scale = :hier`. Under C3, Ψ11 = 1 and c = 0, so δ | Ω ~ N(0, Ω).
- `obs_loglik` (src/observed_data.jl) is the Heckman observed-data likelihood with d* and y_miss
  integrated out. It uses the **full** β, so under `:common` the selection index includes the global
  slopes (the shift g_i; see the 4b lesson). σ23 does not enter it.
- There is no Jacobian term: we condition on Ω and move (a, δ) in their natural coordinates.

**Latent redraw:** immediately after the MH step, whether it accepted or not, redraw every member's
(d*_i, y_miss,i) **jointly** from p(d*, y_miss | y_obs, d, θ_j, Σ_j): d* truncated-normal given y_obs
(y_miss integrated out), then y_miss | (d*, y_obs). `r2_draw(rng, (md, m1, m0), Σ_j, y_i, d_i, 0.0)` does
exactly this, with (md, m1, m0) the unit's full mean (`unit_mean`). Check that the truncation bound with
gd = 0 is d* > 0 for the treated. **Do not** use `update_latent!` for this: it draws y_miss given the
*old* d*, which conditions on a variable the move integrated out.

**Validity** (re-derive this in your report):
- View the step as Metropolis–Hastings on (θ_j, L_j), where L_j is the members' latent data. The proposal
  is θ' ~ q(·|θ) followed by L' ~ p(L | θ', rest). The acceptance ratio reduces to
  π(θ')q(θ|θ') / π(θ)q(θ'|θ), with π the target above, because the latent data are integrated out.
- On rejection, redrawing L ~ p(L | θ, rest) is an extra exact Gibbs step, so it is also valid.
- Nothing after the move may condition on the old L_j.

## 3. Proposal: random walk, adapted during burn-in only

- **Proposal:** θ' = θ + N(0, S_j) with S_j = λ² (n_j · C⁻¹ + P_prior,j)⁻¹, where:
  - P_prior,j is the block's prior precision: the intercept conditional precision, and Ψ11 Ω_j⁻¹ for δ;
  - C⁻¹ is a k×k "per-unit observed information" matrix (k = 4 or 5);
  - λ is a scalar.
- **Symmetry:** S_j depends only on quantities the move holds fixed (n_j, Ω_j, the hyperparameters) and on
  the frozen (C⁻¹, λ). So the proposal is symmetric, and the MH ratio is just π(θ')/π(θ).
- **Adaptation** (`collapsed_adapt::Int`, default 1000 sweeps; 0 = never adapt):
  - Adapt only during the first `collapsed_adapt` sweeps of the chain, counted over all `dpm!` calls
    with `batch_m`. Freeze afterwards.
  - λ: Robbins–Monro on log λ toward an acceptance rate of 0.30.
  - C⁻¹: every 10th adaptation sweep, for clusters with n_j ≥ 10, take the numerical Hessian of the
    **likelihood part only** of log π at θ_j (central differences). If −H is positive definite,
    average −H/n_j into C⁻¹ with a running mean.
  - Start values: C⁻¹ = I, λ = 1. With adaptation off, (I, 1) or user-given values are used, so the
    Geweke harness runs a fixed kernel.
- **Where the state lives:** keep (C⁻¹, λ, the counters and the acceptance tallies) in the sampler state
  so a continued chain uses the frozen proposal. Expose the acceptance rate (post-adaptation) for
  reporting, for example in the state or `GibbsOut`; your choice, document it.
- **Steps:** `collapsed_steps::Int` (default 1) MH steps per cluster per sweep, each followed by the
  latent redraw. One redraw after the last step is also valid; say which you implement.
- **Not in stage 1:** a Laplace/Newton independence proposal. Just report whether it looks cheap.

## 4. Wiring

- `InputParams`:
  - `collapsed_move::Symbol = :none` (`:none`, `:outcome`, `:all`), validated;
  - `collapsed_steps = 1`, `collapsed_adapt = 1000`.
  - Update the InputParams comment block and the constructors. Keep the positional-constructor call
    sites working.
- **`marginal`:** run the move as a new step (iv″) **after the Σ update (iv)** and **before**
  R3/(v), in both rotations (`latent_first` true or false). Update the step list in the
  `dpm_marginal.jl` header.
  - The per-cluster statistics are rebuilt at the start of the label step (`cluster_stats`), so the
    latent redraw needs no cache update. Verify this.
  - Under `:common`, after updating a_j, write the new intercepts into `state_theta[j].beta` (full β,
    `full_beta`) and set Σ_j = `sigma_from_delta_omega(δ', Ω_j)`.
- **`gaussian`:** the same move on the single component, after its Σ update and before its latent step.
- Other samplers: if `collapsed_move != :none`, throw an ArgumentError in `dpm_init`.

## 5. Tests (`test/test_collapsed_move.jl`, included in `test/runtests.jl`)

1. **The target is prior × observed-data likelihood.** For random θ and Ω on a small cluster, the move's
   log-target equals an independently written sum: `logpdf(MvNormal(...))` for the intercept conditional,
   plus `logpdf(MvNormal(c, Ω/Ψ11), δ)`, plus `obs_loglik`, up to a constant. Check it via **differences**
   between two θ values. Cover `:common`, `:cluster`, `gaussian`, both block sizes, and hierarchical on
   and off.
2. **The joint latent redraw is exact.** For a fixed (μ, Σ), compare the moments of many redraws with
   brute force: draw (d*, y1, y0) ~ N3(μ, Σ) and keep the draws whose sign of d* matches and whose y_obs
   falls in a narrow window around the observed value. Alternatively use numerical integration. Treated
   and controls.
3. **Invariance of the move alone.** Fix one cluster's members, labels and slopes. Run only the move,
   with its latent redraw, many times with a fixed proposal. Compare the θ draws with an independent
   long run of `obsdata_sampler`-style RW Metropolis on the same conditional target, or with importance
   sampling from the prior. Use means and variances within MC error.
4. **Wiring.** Defaults are `:none`; validation errors; the step runs in both rotations; adaptation
   freezes after `collapsed_adapt` sweeps (λ and C⁻¹ unchanged afterwards); a continued chain keeps the
   frozen proposal; other samplers throw.
5. The full suite stays green. Report the new count; the pre-change count is 2550.

## 6. Geweke (rotated harness, latent steps first)

Extend `test/GewekeHarness.jl` and `bench/geweke.jl` with a `collapsed_move` option, using the fixed
proposal (adaptation off). Use n = 20, as in the earlier runs (`bench/geweke_6ap_long.md`), C3,
`sigma_scale = :hier`, and 500k sweeps. Runs:
- `marginal :common`, `:outcome` block, hierarchical on;
- `marginal :cluster`, `:outcome`;
- `marginal :common`, `:all`;
- `gaussian`, `:outcome`.

Add δ-related and intercept statistics if they aren't already there. Pass criterion: the same as
earlier phases, max |z| about 3.5 or below, with several seeds for any configuration that exceeds it.
Write `bench/geweke_4g_long.md`.

**Planted bugs.** For each, first decide on paper whether it is truly invalid, then run it:
- **B1:** drop the prior from the acceptance ratio (likelihood only). Invalid: must fail.
- **B2:** skip the move's latent redraw, keeping the old L_j. Reason about whether it is valid given what
  follows in the sweep. The coordinator's view is that it is invalid, because the marginal-ratio
  acceptance ignores L and nothing that follows is an exact joint redraw. Say whether you agree, and
  report the Geweke result either way.
- **B3:** redraw the latent data with `update_latent!` (y_miss | old d*, then d* | y) instead of the
  joint draw. Coordinator's view: invalid (it conditions on the old d*). Verify on paper and run it.
- **B4:** update Σ_j with the new δ but keep σ22, σ33 fixed, instead of Ω fixed. This changes the
  target's coordinates without a Jacobian. Invalid: must fail.

Report |z| for each. If one you expected to fail passes, reason about whether it is actually valid
before blaming the harness.

## 7. Smoke test of mixing and timing (short, about 15 min at most)

`generate_hedonic_data(500, 1234)` with `marginal :common` defaults, 4 chains × 6000 sweeps, saving
2000 draws per chain, burn 25%. Run `collapsed_move = :none`, `:outcome` and `:all` with the same seeds.
Report:
- ESS per 1000 draws and R-hat for PATE, PATT and PATU (`effects()`, `n_g0 = 5`);
- the post-adaptation acceptance rate and the frozen λ;
- seconds per 1000 sweeps.

Put the script in `bench/phase4g_smoke.jl` and its output in `bench/phase4g_smoke_output.md`.

## 8. Report back (then stop)

- Files and commits.
- The validity derivation.
- Test counts.
- The Geweke table per configuration, and the planted bugs with your paper verdict and |z|.
- The smoke-test table.
- Anything that contradicts this spec, and any [VERIFY] item.

Don't write the phase write-up `bench/phase4g.md`; the coordinator does that after stage 2.

**[VERIFY] items:**
(a) The δ | Ω prior N(c, Ω/Ψ11) and the absence of a Jacobian when Ω is held fixed. Check against the
`ridge_block.jl` header.
(b) That `obs_loglik` with the full β gives the right selection index under `:common`, including g_i.
(c) That `r2_draw` with gd = 0 and the full mean is the exact joint conditional.

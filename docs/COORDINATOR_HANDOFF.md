# CausalMixtures.jl: coordinator handoff

*Written 2026-11-27 by the outgoing cloud coordinator ("Repository readme review"). This document is self-contained: a fresh session can take over without the earlier conversations. Save it to `docs/COORDINATOR_HANDOFF.md` and keep it current as the working state of the project.*

---

## 1. Your role

You are the **coordinator** for the sampler rewrite of CausalMixtures.jl. You run in the repo directory on the user's laptop, on branch `sampler-rewrite`.

- **Plan and specify** each phase precisely, including the math.
- **Dispatch** implementation, analysis and review work to subagents, with self-contained briefs. Do small tasks yourself.
- **Verify** results yourself: read the diffs, re-derive the math, sanity-check the numbers. Don't relay a subagent's claims unchecked.
- **Gate** every phase on tests, Geweke and an independent review (§8).
- **Report** to the user at the end of each phase and **ask before** anything in §6.4.

The user follows along from their phone, using Remote Control (`/rc`). Keep your end-of-phase reports short, structured and decision-oriented.

**Before you start:**
1. Read `docs/model_and_computation.md` (v1.0, the current account of the model, priors, samplers and validation; its formulas are checked against the code by `docs/checks/model_doc_checks.jl`) and the README. The claude.ai companion pages (plan, math draft v0.2) are historical.
2. Skim the `bench/phase*.md` write-ups. `docs/implementation_plan.md`, `docs/sampler_review.md` and `docs/priors.md` are historical.

---

## 2. Project in one paragraph

CausalMixtures.jl is a Bayesian nonparametric causal-inference package. It fits a **Dirichlet-process mixture (DPM) of trivariate Gaussian selection / potential-outcome models**:

$$\mathbf z_i=(d_i^*,y_{1i},y_{0i})'=H_i^c\beta^c_{c_i}+H_i^g b+\varepsilon_i,\qquad \varepsilon_i\sim N_3(0,\Sigma_{c_i}),\ \sigma_{11}=1,$$

with $d_i=1(d_i^*>0)$ and $y_i=d_iy_{1i}+(1-d_i)y_{0i}$.

- **Estimands:** PATE, PATT and PATU. The distribution of individual gains depends on the unidentified $\sigma_{23}=\mathrm{Cov}(u_1,u_0)$, also called $\sigma_{10}$.
- **Motivation:** the user's dissertation, a causal hedonic model of a school-choice reform (Champaign, controlled choice from about 1997/2002) against Urbana.
- **The goal of this rewrite:** correct, fast and validated samplers, and a documented model.

---

## 3. Where things are

| What | Where |
|---|---|
| Code | `src/`. Design A sampler: `src/dpm_marginal.jl` (`model = "marginal"`). Shared steps: `src/sampler_functions.jl`. Observed-data likelihood and gold standard: `src/observed_data.jl`. Prior simulator: `src/prior_predictive.jl`. Simulation: `src/simulation_utils.jl` (`simulate_selection`). Effects: `effects()` and `partition_summary()`. Diagnostics: `rhat`, `ess_bulk`, `chain_diagnostics`. |
| Tests | `test/runtests.jl`, about 3,340 tests in about 6 minutes. Geweke harness: `test/GewekeHarness.jl`; the long runs are opt-in with `CM_GEWEKE=1`. Long recovery tests: `CM_LONG=1`. |
| Benchmarks and write-ups | `bench/phase*.md`, one per phase, with the evidence. Coverage harness: `bench/coverage.jl` (resumable, process shards) and `bench/coverage_summary.jl`. Tier 1 results: `bench/phase6b.md` and `bench/coverage_tier1_summary.md`. |
| Method | `docs/model_and_computation.md` (v1.0; code map and defaults in its appendices; checks in `docs/checks/model_doc_checks.jl`). |
| Plans and reviews (historical) | `docs/implementation_plan.md` (repo copy of the plan page), `docs/sampler_review.md` (original math review and bug list, Appendix A), `docs/priors.md` (Phase 2). Briefs: `docs/briefs/`. |
| Companion pages (historical) | Plan: https://claude.ai/artifact/D95pcHqUCeSUAyH7pPzbkG. Math document draft v0.2: https://claude.ai/artifact/D7LBHzy5uXxo6q9teqnWoU. Original math review: https://claude.ai/artifact/3koW6iaGsEvZiLYDH4RH8b. |

**Git:** work on `sampler-rewrite`. Make small commits, each with its test. The **user pushes**; you don't. The old cloud session's branch `claude/repo-readme-review-8cvd5u` is unused.

---

## 4. History: what was learned, phase by phase

| Phase | Outcome |
|---|---|
| Review | The original `dpm` new-cluster weight was biased about 220×. Prior β draws used the precision as the covariance. The α update was deterministic. Blocked weights aliased across saved iterations. PPD covariates were sliced by position. Full list with status: `docs/sampler_review.md`, Appendix A. |
| 0–1 | Baseline restored, and every local bug fixed with a test. |
| 2 | Prior calibration on the standardized scale. The old C0 prior sent every unit into treatment-separated clusters. The calibrated prior **C3**: d* intercept $N(0,0.5^2)$, outcome intercepts $N(0,1)$, probit slopes $N(0,0.5^2)$, outcome slopes $N(0,0.5^2)$ per cluster or $N(0,1)$ when shared, $\rho=10$, $R=\mathrm{diag}(0.1,0.153,0.153)$, $\alpha\sim\mathrm{Gamma}(2,2)$. |
| 3 | Refactor: vector state, block-identity updates, explicit `rng`, thinned output. `blocked` became 14× faster. |
| 4a | **Design A**: Neal's Algorithm 8 with $G$ and the cluster coefficients $\beta^c$ integrated out, auxiliary Σ draws, and `slopes = :common` (default) or `:cluster`. Geweke harness and diagnostics added. |
| 4b | **R2**: a joint $(c_i,d_i^*,y_{\text{miss},i})$ step scored on the observed data. Under `:common` the probit term and the truncation need the global shift $g_i=\tilde w_i'\tilde\gamma$; the coordinator's formula omitted it, and Geweke caught it with \|z\| = 62. ATE ESS rose 1.8–3.8×. A cached $Q^{-1}$ made it about 2× faster. |
| 4c | **R3**, a collapsed $\sigma_{23}$ step: valid, but no mixing gain. $\sigma_{23}$ isn't the bottleneck. Now off by default. |
| 4d | Hierarchical cluster intercepts $a_j\sim N(m,T)$ with conjugate hyperparameter updates, on by default. Separated-units diagnostic added. |
| 4e | Diagnosis: a ridge between the intercept and $\sigma_{1k}$ in the observed-data posterior. *Its mechanism was later corrected in 4f.* |
| Review | An independent review found the sampler correct, but the Geweke harness overwrote the latent data, so the latent update was never tested. **Fixed:** the harness now runs the latent steps first. |
| 4f | Option A, a joint draw of the complete-data coefficients and δ: valid, but **no gain**. Given the latent data, the intercept and $\sigma_{1k}$ are uncorrelated. The slow coupling is **θ ↔ (d\*, y_miss)**, classic data augmentation. Now off by default (`ridge_block = false`). Option B (per arm, with $y_{\text{miss}}$ integrated out) still conditions on d*, so it would fail for the same reason. It is kept on the roadmap at the user's request. |
| 5 | `effects()`: per-draw PATE, PATT, PATU, SATT and SATU, with $\mathrm{Dir}(n_j,\alpha)$ weights and closed-form TT/TUT. `partition_summary()`. The predictive-gain functions are relabelled, and the README is fixed. |
| 5b | A gold-standard observed-data sampler with no data augmentation (`src/observed_data.jl`). The data-augmentation chains match it exactly. The PATU miss was the **real posterior** under C3's Σ scale, not mixing. |
| 6a | `simulate_selection`, with scenarios `:gaussian`, `:mixture`, `:skewed`, `:roy` and `:weak_iv`; realistic and diagnostic modes; and population and sample truth. Also the `r = :auto` option, recovery tests and the coverage harness. |
| 6a′ | **Learned Σ scale** (`sigma_scale = :hier`): $r_k\sim\mathrm{Gamma}(2,\ \text{rate }2/0.153)$ with the conjugate update $r_k\mid\Omega\sim\mathrm{Gamma}(a_r+K\rho/2,\ b_r+\tfrac\rho2\sum_j(\Omega_j^{-1})_{kk})$. Geweke passes. Raw $k$ is inflated by tiny DP-tail clusters, so report $k_{\ge5\%}$ instead. |
| 6b tier 1 | 1600 replications (`bench/phase6b.md`). C3 fails on mixture data at $R^2=0.95$: PATT coverage 0.48 and 0.61, with 23–33% of units separated. `:hier` gives 0.93 and 0.85. `:hier` has the lower RMSE in 16 of 24 cell-estimands. **Decision: make `:hier` the default.** |
| Task 0 | (2026-11-27, `942ecdb`) `sigma_scale = :hier` is the default for `marginal` and `gaussian`; `:fixed` for samplers without it. |
| 6c | (2026-11-27, `bench/phase6c.md`) Mixture PATT shrinkage at n = 500 is caused by the **selection-intercept prior** (sd 0.5, $\tau_d^2$ mean 0.25) pulling cluster propensities together. The hierarchy helps (off is worse); widening only `sd_intercept_d` to 1 cuts PATT bias by 0.11–0.13 (31/32 paired reps). Treated units co-cluster across types, but that is correct uncertainty (y1 is type-blind in this DGP), not bias. **User decision (2026-11-27): don't change `sd_intercept_d` yet; do 4g first, then a tier-1-style run testing `sd_intercept_d = 1` together with option D (ask for compute approval).** |
| 4g | (2026-11-27, `bench/phase4g.md`) Collapsed move valid (Geweke, planted bugs, review). Unimodal data: 2–6× effect ESS at +6–25% time. Mixture n = 2000, r2 = 0.95: chains get trapped with a 0%-treated cluster (prior-only missing-arm intercept, a_d drifting); trapped reps 6/20 off, 8/20 `:outcome`, 2/20 `:all`, but the plan critique showed this is not significant (McNemar p = 0.22) nor robust to the criterion; a gaussian rep is trapped in every arm. Gaussian `:all`: 1.9–2.3× ESS. PATT 0.65 withdrawn (tier-1 reps reproduce bit for bit; 20 reps can't measure coverage). No default change; the decision is folded into the next coverage run. |
| 6d | (2026-12-03, `bench/phase6d.md`) Pre-registered 2×2 (sd_intercept_d 0.5/1 × move none/`:all`), 6 cells, 40–150 reps; arm C = tier 1 bit for bit. `:all` passes the move rule at sd 0.5 (gaussian ESS 1.6–2.3×, +10–13% time, stuck rate −13 pts via higher ESS, not trap repair); fails at sd 1 on one ESS ratio (1.49). `sd_intercept_d = 1` fails (stuck rate +7–8 pts vs same move) despite PATT coverage 0.83→0.94. User decided: `:all` default for `marginal` only; `sd_intercept_d` stays 0.5; HD-vs-C test not run (moot once D is the baseline). Mixture n = 2000 still stuck in 43–70% of reps. |
| 6e | (2026-12-03, `bench/phase6e.md`) **`collapsed_move = :all` is now the `marginal` default** (gaussian too since 6f; others `:none`). z03, 20 weak-IV datasets: `:all` 2.1–3.8× ESS vs off, R-hat > 1.1 in 12 → 0 datasets; `:outcome` ~8% ahead (n.s.). Adaptive sweeps (1–`collapsed_adapt`) are not π-invariant: warnings in `dpm!` and `effects` (`GibbsOut.sweep0`). Geweke marginal `:cluster :all` (hier, no-hier, ridge, R3) passes. `coverage.jl` has `move=` (default `none`) and reproduces tier 1. Gaussian model: `:all` 2.8–7.7× ESS (report only; default unchanged, pending the user). |
| 6f | (2026-12-04, `bench/phase6f.md`) **`:all` is now the `gaussian` default too** (user approved, incl. the no-intercept error). Rule: bottleneck-ESS per second vs off ≥ 1 in every family: base 1.88, z3 (strong IV) 1.43, `simulate_selection` n = 500 1.37, n = 2000 1.65 (CI lower bounds > 1.1); time ×2.0–2.5. Geweke gaussian `:all` (500k; R3, ridge, 20 steps at 200k) passes. Full suite 2857 pass. Also `test_auto_scale.jl` fixed (pinned `:fixed`; broke at 942ecdb). Next: Phase 7 (`docs/briefs/phase7_brief.md`), mixture n = 2000 mixing, diagnosis first. |
| 7 stage 1 | (2026-12-05, `bench/phase7_diag.md`) Diagnosis of mixture n = 2000 stuck chains (188 chains replayed bit for bit). 37 stuck reps = 21 slow (partition-borne variance; a partition move would gain ≤ ~2×) + 16 trapped. Trap is not a genuine mode (no lasting re-entry), comes from the early transient, in two kinds: inflated-scale lock (5/15) and d-sorted partition (10/15). **F6, holding (b, m, τ²) at a one-cluster fit for sweeps 1–500, removes persistent traps (7 → 0 of 56 chains; stuck 11 → 3 of 14 trapped reps; p ≈ 0.01)**; expected overall stuck 37% → ~25%. Pending the user: F6 as default; slow mixing: compare a partition move against 2× M first. |
| 7 stage 6 | (2026-12-06, brief `docs/briefs/phase7_flip_brief.md`, part A; evidence `bench/phase7_confirm.md`) **The burn-in hold (F6) is the `marginal` default.** `InputParams.burnin_hold::Union{Int64,Symbol}`, keyword default `:auto`; `hold_sweeps(p)`, its only reader, resolves `:auto` on every read to `AUTO_HOLD = 500` for `marginal` + `:common` + hierarchical and to 0 otherwise. Positional constructors (incl. the 3-argument form) give 0. An explicit Int > 0 out of scope still throws; `:auto` follows a later change of `model`/`slopes`/`hierarchical` and never throws (unlike `sigma_scale`, `collapsed_move`). Warnings print e.g. `burnin_hold = :auto (500)`. Every marginal `:common` hierarchical seed's output changes; the old bench scripts pin `burnin_hold = 0`. Saves made with Phase 7's Int64 field still load (checked with Serialization and JLD2; the brief expected they would not). Tests: `test_burnin_hold.jl` 277 pass; full suite 3136 pass, 0 fail (5.0 min wall on a shared machine, not a timing). Pins of `burnin_hold = 0` in existing tests: the 6e move-warning testset, the effects y-scale test, the sigma-scale r-wiring run. Checks (`bench/phase7_stage6.md`): B1, the hold costs 1–2% per chain; B2, the hold plus 2× M leaves 4 of the 28 F-stuck n = 2000 reps stuck (bar 14; vs L p = 0.75), so the README now advises about 2× the sweeps at n ≈ 2000. |
| docs v1 | (2026-12-14, brief `docs/briefs/docs_v1_brief.md`) `docs/model_and_computation.md` v1.0: v0.2 committed verbatim (`da3d541`), then rewritten against the code (every formula cited; code map pinned to `da3d541`; defaults table generated from Julia); `docs/checks/model_doc_checks.jl` checks the stated formulas against the code (1208 pass, about 1 min); references checked on Crossref with DOIs; renders with quarto and pandoc. README rewritten: recommended workflow with `model = "marginal"` set explicitly, warnings table, run-length and R-hat guidance, dated upgrade notes; every block runs (about 2 min). Three reviews (formulas, references/validation/style, README), all fixes applied. The user's style requirement (plain, not AI-sounding) is in the brief. |
| code fixes | (2026-12-15, brief `docs/briefs/code_fixes_brief.md`, branch `code-fixes`) **`InputParams()` now defaults to `model = "marginal"`, `scale_data = (true, true)`**; positional forms unchanged; 30 test calls pinned to the old values, 2 default assertions updated, no bench pins needed. `dpm_combine_outputs` keeps all seven vectors, sorts by sweep, returns a new output and checks keys, `thin`, gaps and overlaps; new `dpm_save` (no sweeps); `dpm_dump!` = `dpm_save` + continuation, key `sweep0 + 1 : batch_m`; save/load exported. `rand_ppd(...; burn)` with the `effects` burn-in warning. `fmn` warns that α is fixed. One no-intercept error for `marginal` naming every setting. No sampler update changed: explicit-settings chains are bit-identical to `12b6fed` for all five models. Full suite 3341 pass; doc checks 1208 pass; README blocks run clean. |
| coverage tiers | (2026-12-16, brief `docs/briefs/coverage_tiers_brief.md`, write-up `bench/coverage_tiers.md`) One arm, the README defaults at M = 12000, n = 2000, 680 reps, 12 h 55 min, no failures. Tier 2 (`:skewed`, `:roy`): PATE/PATU cover 0.93–1.00, |bias| ≤ 0.006; **PATT covers the population truth 0.78/0.83 at r2 0.95** (model problem, under-covered; bias < 0.002). Post hoc: PATT's interval holds the sample's treated covariates fixed, so it misses sample-to-population variation (sample truth covered 0.97/0.95; same pattern at 0.91 on Gaussian in tier 1). Tier 3: no finding (min 0.88). Tier 4 (median F 6–24): coverage 0.97–1.00, intervals ~3× wider, 21–51/60 converged. Tier 1b: stuck 72/100 → 7/100 on the same data, coverage unchanged. No default changed. README (effects, instruments) and math doc §5.3/§5.5 updated. Open for the user: an `effects` option giving PATT/PATU intervals for the population target. |
| population target | (2026-12-23, brief `docs/briefs/population_target_brief.md`, write-up `bench/pop_target.md`, branch `population-target`) **`effects(...; target = :population)`**, opt-in: one Dirichlet(1,…,1) weight vector per draw, shared by PATE, PATT and PATU, realized d kept. `:conditional` stays the default and is bit-identical to before. Judge convergence on `:conditional`. Confirming run: `:roy`, `:skewed`, `:gaussian`, r2 0.95, n = 2000, 180 new reps, 3 h, no failures. Pooled PATT coverage 0.839 → 0.922; the rule (≥ 0.918) passed by one replication. PATT intervals 26% wider. One flag under `:population`, `:gaussian` PATE 0.883, undetermined. Making it the default (option C) waits for evidence on mixture data, n = 500, `slopes = :cluster`, weak instruments and realistic effect sizes. |

---

## 5. Current state of the code

- **Samplers:**
  - **`marginal` (Design A)** is the main sampler. Defaults: `slopes = :common`, `label_step = :r2`, `hierarchical = true`, `sigma23_step = false`, `ridge_block = false`, `sigma_scale = :hier` (Task 0, done; `:fixed` for the non-Design-A samplers), `collapsed_move = :all` (6e), `burnin_hold = :auto` (Phase 7 stage 6: a 500-sweep burn-in hold for `:common` + hierarchical, none otherwise).
  - **`gaussian`** is the k = 1 benchmark.
  - **`blocked`** is a cross-check for effects only. It is unreliable for $k$.
  - **`dpm`** is the original sampler, superseded; its biased new-cluster step remains.
  - **`fmn`** is legacy.
- **Validation status:** Geweke passes in both slope modes, for `gaussian` and for `blocked`, with the rotated harness and a battery of planted bugs that fail. The full suite passes (3136 at Phase 7 stage 6; `test_auto_scale.jl` fixed in d9ebcbe).
- **Performance:** about 1 s per 1000 iterations at n = 500 (`:common`), against 0.4 s for `blocked`.

---

## 6. Decisions and standing rules from the user

### 6.1 Model and method decisions (already made)
- Use Design A (marginal sampler with Algorithm 8, β integrated out), with R2 and hierarchical intercepts.
- Shared slopes (`:common`) by default; per-cluster slopes (`:cluster`) as an option.
- C3 is the calibrated prior. **The learned Σ scale (`:hier`) becomes the default (Task 0).** `r = :auto` stays an option.
- R3 and the ridge block stay available but off by default.
- Individual gains come later: a $\sigma_{23}$ prior-sensitivity tool (re-draw $\sigma_{23}$ on saved draws, reusing R3's slice sampler) plus Fréchet–Makarov bounds.
- Option D (Phase 4g) is the next mixing fix; C (ASIS) is the fallback; B stays on the roadmap.
- Roadmap: `model = "did"`, a mixture difference-in-differences for the Champaign–Urbana design. It is identified by parallel trends, with the deconvolution caveat for the distribution of $\tau$. That study used a repeated cross-section, a 2002 event date and visual pre-trends. See the review page, §10–11.
- Math documentation is written in Markdown with LaTeX (Quarto-friendly). The user will convert it to LaTeX for a paper.

### 6.2 Working preferences
- Work phase by phase. **Stop at the end of each phase** and report.
- Use web search to validate literature claims. Say what is from memory and what is verified.
- Ask clarifying questions when intent is unclear.
- Keep reports short and plain. The user reads on a phone.

### 6.3 Git
- Small local commits, each with tests. The user pushes.
- Don't rewrite pushed history.

### 6.4 Always ask before
- changing a **default** or a model/prior specification;
- starting **long compute** (anything over about 1 hour; give a design with a time estimate);
- **model changes** (new parameterizations or estimands), or abandoning a roadmap item.

---

## 7. Next work, in order

### Task 0: make `sigma_scale = :hier` the default (approved) — ✅ done 2026-11-27, `942ecdb`
One commit. Update `InputParams`, `setup_default_priors`, the docstrings and README, and the tests that assumed C3.

### Phase 6c: diagnose tier-1 open issue (a) — ✅ done 2026-11-27, `bench/phase6c.md` (user: keep `sd_intercept_d = 0.5` for now; re-test 1.0 with option D after 4g)
**The problem:** mixture PATT under-covers at n = 500 under both priors (0.72 / 0.83, bias about −0.2; −0.06 at n = 2000).

**Hypotheses:**
- the hierarchical intercepts shrink the type-specific gains toward a common mean;
- the $\beta^c$ prior is too tight;
- a small treated type is merged into another.

**Experiments:**
- rerun mixture at n = 500 and $R^2\in\{0.5,0.95\}$, 50 reps, with `hierarchical` on and off;
- the same with the intercept and slope priors widened 2×;
- partition recovery: the point partition against the true types, and co-clustering by true type.

**Deliverable:** report findings and recommend. Don't change defaults without approval.

### Phase 4g: option D, a collapsed observed-data move (approved in principle) — stage 1 ✅ done 2026-11-27 (brief `docs/briefs/phase4g_brief.md`; Geweke `bench/geweke_4g_long.md`; smoke `bench/phase4g_smoke_output.md`; review clean). Stage 2 ✅ done 2026-11-27 (`bench/phase4g.md`): 2–6× effect ESS on unimodal data; on mixtures a separation trap dominates (trapped reps 6/20 off, 8/20 `:outcome`, 2/20 `:all`). Decided in 6d/6e: `:all` is the `marginal` default (Phase 6e).
**Why:** mixing on mixture data is poor even with a strong instrument. R-hat > 1.1 in 42–93% of PATE/PATU replications in tier 1. The cause is the θ ↔ (d\*, y_miss) coupling.

**The move,** per occupied cluster $j$:
1. Parameterize $\Sigma_j$ by $(\delta_j,\Omega_j)$, with $\delta=(\sigma_{12},\sigma_{13})$ and $\Omega=\mathrm{Cov}(u\mid v)$. The prior is $\delta\mid\Omega\sim N(0,\Omega)$ under C3, with $\Omega\sim IW_2(\rho,\mathrm{diag}(\rho r))$.
2. Metropolis–Hastings update of the block $(a_{1j},a_{0j},\delta_{1j},\delta_{0j})$, optionally with $a_{dj}$, **holding $\Omega_j$ and everything else fixed**.
   - The target is the prior (hierarchical intercepts, $\delta\mid\Omega$) times the **observed-data** (Heckman) likelihood of the members, with d* and y_miss integrated out. It is implemented and unit-tested in `src/observed_data.jl`.
   - Note that $\sigma_{kk}=\Omega_{kk}+\delta_k^2$ changes with δ.
3. Then immediately **redraw** every member's latent data from its full conditional: d* truncated-normal given y_obs, then y_miss given (d*, y_obs). This is a partially collapsed step; nothing may condition on the old latent data.

**Proposals:**
- a random walk with covariance adapted **during burn-in only** and frozen afterwards;
- compare it with a Laplace/Newton independence proposal if that's cheap.

Make it an option, `collapsed_move`.

**Tests:**
- a unit test that the target equals the prior times the observed-data likelihood;
- long Geweke runs (both slope modes, plus `gaussian`);
- planted bugs: drop the prior from the acceptance ratio; skip the latent redraw (this may be valid, so say so if it is).

**Mixing study:** `collapsed_move` on vs off, on:
- the tier-1 cells mixture n = 2000 $R^2=0.95$ and gaussian n = 2000 $R^2=0.95$;
- `generate_hedonic_data(500, 1234)` and its weak-IV variant.

Report ESS per 1000 draws for PATE/PATT/PATU, the share of replications with R-hat > 1.1 (16 chains, or a 20-replication mini coverage run), acceptance rates and timing.

### After 4g (ask before each)
- **Coverage tiers 2–4:** ✅ done 2026-12-16 (see the history row). Population-target intervals: ✅ opt-in, done 2026-12-23 (see the history row). Left: whether to make them the default.
- **Minor:** a weaker $r$ hyperprior to trim the n = 500 tails.
- **Gains tools:** the $\sigma_{23}$ sensitivity tool plus Fréchet–Makarov bounds (the bounds formula is marked **[verify]** in the math document).
- **Finalize documentation:** ✅ done 2026-12-14 (docs v1; see the history row). Left: Heckman 1979's last page (161 or 162).
- **Code fixes:** ✅ done 2026-12-15 (see the history row). Left: effects approximate G′ by n_g0 G0 draws (documented, §4.1; a candidate improvement); an α update for `fmn` (needs its own conditional and a Geweke test); `trace_ate`'s weights ignore the new-cluster mass.
- **Roadmap:** `model = "did"`, and option B (B is expected to fail for the same reason as A, but the user wants it kept).

---

## 8. Working method: the phase gate

For every phase that changes sampler math:
0. **Critique the plan before dispatch** (added 2026-11-27 at the user's request; the earlier coordinator always did this). Every brief and every study design, including mixing and coverage runs and pre-stated decision rules, gets a fresh-context critic subagent before any implementation or compute. Revise the plan, then report the critique's main points to the user along with the plan. Also critique a write-up's conclusions before it drives a default change.
1. **Specify** the math precisely in the brief, including the validity argument (Gibbs, partially collapsed Gibbs or MH) and the exact formulas. Mark uncertain formulas **[VERIFY]** and require the implementer to re-derive them.
2. **Implement**, with unit tests against brute force (numerical integration, Monte Carlo or a dense build).
3. **Geweke:** a long run with the rotated harness for every affected sampler and slope mode, plus planted bugs that must fail. **Before declaring a planted bug "must fail", check that it really is invalid.** Two of the coordinator's planted bugs turned out to be valid samplers.
4. **Mixing or coverage evidence,** with multiple chains, R-hat, ESS and seeds. Report label-invariant quantities only.
5. **Independent review:** a fresh-context subagent reads the diff against the spec and reports CONFIRMED / PLAUSIBLE / UNSURE findings with file:line. Verify its findings yourself before acting on them.
6. **Write up** `bench/phaseX.md`, commit, then **stop and report** to the user: what changed, the evidence, flags and decisions needed.

**Subagent briefs must be self-contained:** files, the spec, exact formulas, acceptance criteria, what not to touch, and "stop and report if the code contradicts the spec". Prefer one implementer at a time on sampler code, to avoid conflicting edits. Run reviews and analyses in parallel when they're read-only.

---

## 9. Lessons learned (avoid repeating these)

- **Shifted latent scales:** when a latent variable is centred by a global part, any truncation or probit term must include the shift (the 4b R2 bug).
- **Conditioning:** a ridge in the observed-data posterior is not necessarily a ridge in the complete-data conditional (4e → 4f). Check the conditional you actually sample before designing a blocked move.
- **Prior scales:** weakly identified quantities, here the selection correction $\sigma_{1k}$, are prior-driven. Prior scales matter (5b). Calibrate on data with realistic $R^2$, and prefer learned scales.
- **Geweke blind spots:** steps whose output is overwritten before any statistic sees it are invisible (the harness gap). Keep the latent steps first in the harness.
- **Planted bugs:** a planted bug that passes may be a valid sampler. Reason about it before blaming the harness.
- **Pilots:** pilots with about 10 reps can point the wrong way (C3 vs `:hier` on mixture data). Confirm with real replication counts.
- **Coverage with poor mixing:** near-1.00 coverage can come from chains disagreeing and widening the pooled interval. Always report R-hat alongside coverage.
- **Raw $k$:** it is inflated by tiny DP-tail clusters. Report $k_{\ge5\%}$.

---

## 10. Kickoff checklist for the new coordinator

1. Save this file as `docs/COORDINATOR_HANDOFF.md`. Read the plan page, the math document, `docs/implementation_plan.md` and the `bench/phase*.md` write-ups.
2. Run `git status` and `git log --oneline -15`, and confirm the tier-1 commits (summary `0d6c9b9`) are present. Run the test suite once.
3. Do **Task 0**, then brief and dispatch **Phase 6c**. Report to the user when it's done.
4. Keep `docs/implementation_plan.md` (progress table) and this handoff up to date as phases complete.

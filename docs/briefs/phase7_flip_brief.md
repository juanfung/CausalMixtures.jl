# Phase 7 stage 6: the burn-in hold becomes the marginal default; two checks

Written 2026-12-06, after the confirmation run (`bench/phase7_confirm.md`).

The user approved, on 2026-12-06:
- the flip described in part A, which goes through the gate (implementation, tests, then an
  independent review);
- both checks in part B.

## A. The default change

### Spec

- **The field.** `InputParams.burnin_hold::Union{Int64,Symbol}` takes an `Int >= 0` or `:auto`.
  - The constructor throws on anything else.
  - The keyword constructor's default is `:auto`.
  - The positional constructors keep 0, the old behaviour, as they do for `collapsed_move`.
- **Resolution.** A new function `hold_sweeps(p::InputParams)::Int` is the only reader of the field:
  - an Int value is returned as it is;
  - `:auto` gives `AUTO_HOLD = 500` when `p.model == "marginal" && p.slopes == :common &&
    p.hierarchical`, and 0 otherwise.
  - It is evaluated whenever the hold is read: at `dpm_init`, at every `dpm!` call, by `effects`, and
    by the warnings.
  - So changing `model`, `slopes` or `hierarchical` after construction can never make `:auto`
    throw.
- **`check_burnin_hold`.** It throws only for an explicit `Int > 0` out of scope. Its message stays
  as it is.
- **Every current reader of `p.burnin_hold` goes through `hold_sweeps`:**
  - the H in `marginal`'s sweep;
  - the `dpm!` warnings `warn_adapting` and the hold ≥ `collapsed_adapt` warning;
  - the `effects` warning `warn_burn_adapt`.
  - The messages print the resolved number. When the value is `:auto`, they say so, for example
    "burnin_hold = :auto (500)".
- **Unchanged:**
  - `test = true` disables the hold;
  - the fit is computed only when `batch_m == 0` and M > 0;
  - the resume behaviour, the fit itself, and its RNG use.
- **Documentation:**
  - the `gibbsinput.jl` comment block and the README's `burnin_hold` entry;
  - the README upgrade note, adding that every marginal `:common` hierarchical seed's output
    changes;
  - the guidance: at n ≈ 2000, run about 2× the sweeps (Phase 7). It is evidenced for that setting
    only.
- **Handoff:** a row for this stage, and the status line.

### Tests (`test/test_burnin_hold.jl`, updated)

- **Defaults:**
  - `InputParams().burnin_hold === :auto`, and so for every model.
  - The positional constructors give 0.
  - `hold_sweeps` gives 500 for marginal `:common` hierarchical, and 0 for `:cluster`, for
    `hierarchical = false`, and for every other model.
- **Mutation:** build with `model = "marginal"`, then set `slopes = :cluster`. `dpm_init` and `dpm!`
  run without an error and without a hold. With an explicit Int value, the same mutation still
  throws.
- **Equivalence:** `:auto` in scope is bit-identical to an explicit 500; out of scope it is
  bit-identical to 0. Same seed, a short chain, compared on the saved draws.
- **Warnings:** the `:auto` default warns on a short default chain (M ≤ 500), and the message shows
  the resolved number.
- **Existing tests that now run with the hold on** (marginal with default settings): keep the
  default where the test is about the user-facing defaults.
  - Pin `burnin_hold = 0` where the test checks the plain kernel, or where its assertions or its run
    time depend on short-chain behaviour.
  - List every pinned test in the hand-back, with the reason.
  - Geweke runs use `test = true` or the harness's own path. Confirm that they are unaffected.
- **The full suite must pass**, and the time it takes is reported.

## B. Two checks (results only; neither can reverse A)

Both use explicit `burnin_hold` values, so they do not depend on A's code. They run on the current
committed tree. A's implementation is done in a separate worktree.

### B1. Timing, D against F (informational)

- **Setup:** one process, one thread (`OPENBLAS_NUM_THREADS=1`, `-t 1`), nothing else running.
- **Cells:** 6d's mixture n = 2000 r2 = 0.95 and mixture n = 500 r2 = 0.95, reps 1–3 of each.
- **Runs:** chain 1 only, M = 6000, thin 3, 6d's settings.
  - The arms run in ABBA order per rep: D, F, F, D. Each arm runs twice per rep.
  - Only the `dpm_init` + `dpm!` time is measured, after a compile run.
  - The one-cluster fit is timed separately, as a `burnin_fit` call on the same state.
- **Reported:**
  - per cell, the median ratio F/D of time per chain;
  - the fit's time in seconds, and as a share of a 6000-sweep chain.
- **Pre-stated use:**
  - If the median ratio is above 1.10 in either cell, the README states the cost.
  - If any ratio is above 1.5, I report it to the user before the flip lands.
  - Nothing else follows from it.

### B2. F plus 2× M on the reps that F leaves stuck

- **Reps:** every (cell, rep) on the two mixture n = 2000 cells where arm F is stuck (PATE or PATU
  R-hat > 1.1), from `bench/phase7_confirm.shard*.csv`. That is 28 reps; the list is written to a
  file before the run.
- **Arm G:** `burnin_hold = 500`, M = 12000, thin 6. Everything else is 6d's, with the same seeds.
  - G's sweeps 1–6000 should be F's chain exactly, as L extended D.
  - G records F's window statistics the way L does, so a G-window check against the F rows confirms
    it: every chain mean within 0.25 sd.
  - If the check fails, the result is reported as void.
- **Rule (pre-stated):** among the 28 reps, G is stuck (PATE or PATU R-hat > 1.1 over G's
  post-burn-in draws) in at most 14. If so, the guidance "the hold plus about 2× M" is confirmed;
  otherwise it is reported as not confirmed, and the guidance is restated.
- **Also reported:**
  - G's trapped reps, under the confirmation run's definition on G's own chains;
  - the median max R-hat for F, G and L on the same 28 reps;
  - rep 52 of mixture n = 2000 r2 = 0.95 (the near-miss) under G.
- **Caveat stated up front:** the reps were selected on F's R-hat, so some of the fall is regression
  to the mean. The confirmation run bounds this: F's fresh streams left 17 of 23 of D's slow reps
  stuck.
- **Cost:** 28 tasks × about 640 s on 8 processes, about 45 minutes.
- **Harness:** `bench/phase7_confirm.jl`, with an arm G = (hold, 2), a `phase=fl` that reads the rep
  list, and output in `bench/phase7_fl*.csv`. The summary script is `bench/phase7_fl_summary.jl`.
  The harness and the summary are reviewed before the launch.

## Order

1. Critique this brief.
2. B1 runs alone on a quiet machine.
3. B2 runs, while A is implemented in a worktree.
4. A is reviewed and merged into the branch, then the full suite runs.
5. Write-up.

## Plan critique (fresh context), as adopted

Verdict: proceed after fixes. The design is sound. The B2 equality claim holds: `dpm_init` does not
depend on M, the fit's `rand(rng, UInt64)` comes before sweep 1 in both arms, `update_out!` draws
nothing, and the adaptation is keyed on the sweep number. All of the critique's fixes are adopted.

**A, as amended:**
- **Positional and 3-argument forms.** `InputParams(m, s, v)` passes `burnin_hold = 0` explicitly,
  like the other positional forms.
- **Validation:**
  - `hold_sweeps` throws on any Symbol other than `:auto`, and on any Int below 0.
  - `check_burnin_hold` calls `hold_sweeps`, so a mutated field is validated.
  - The inner constructor accepts any `Integer` and converts it to `Int64`. It throws on non-integer
    numbers.
- **Readers:**
  - `warn_hold_adapt`, called in `dpm_init` (`dpm_init.jl:221`, 306–308);
  - `dpm_dump!`, at `dpm_init.jl:381`;
  - `dpm_marginal.jl:687`, 748;
  - `dpm_init.jl:292–295`;
  - `effects.jl:202–211`.
  - Add a test that continues a chain with `dpm_dump!` under `:auto`.
- **Comments and docstrings:**
  - Update the "off by default" text at `effects.jl:149`, `dpm_marginal.jl:648` and
    `gibbsinput.jl:82`.
  - The README must document the exception: `:auto` is recomputed after a mutation, unlike
    `sigma_scale` and `collapsed_move`. Example: `InputParams(model = "dpm")` followed by
    `p.model = "marginal"` gets the hold but not the collapsed move.
- **Old bench scripts:** `phase6d.jl`, `coverage.jl`, `phase6c.jl` and `phase6e_z03.jl`, and any
  other bench script that builds marginal `:common` hierarchical params by keyword, pin
  `burnin_hold = 0`. Their recorded results stay reproducible.
- **Serialization:**
  - The upgrade note adds that saves made with Phase 7's Int64 field will not load either.
  - Add a JLD2 round-trip test (or Serialization, whichever the package uses) with `:auto`.
- **More tests:**
  - the `warn_hold_adapt` message with `collapsed_adapt <= 500` under `:auto`, showing
    ":auto (500)";
  - the `effects` warning under the defaults with `collapsed_move = :none` and a small burn;
  - confirm that Geweke calls `marginal_sweep!` directly (`GewekeHarness.jl:201`), so it is
    unaffected.
- **The "about 2× the sweeps" guidance** goes into the README only after B2.

**B1, as amended:** split each timed chain into three calls on one RNG stream.
- **The fit:** `burnin_fit`, warmed up, timed on a copied rng and state.
- **Sweeps 1–500:** `dpm!` with M = 500.
- **Sweeps 501–6000:** `dpm!` with M = 5500.
- **Reported:** per-sweep time of each part per arm, and the mean J (number of clusters) per arm.
  The F/D ratio of the sweeps-1–500 time is the hold's cost while active; the ratio for sweeps
  501–6000 is the change after the hold.
- `GC.gc()` before each timed call. The repeated runs measure only machine noise, so the effective
  sample is 3 reps per cell; this is stated.
- The pre-stated thresholds (1.10, 1.5) apply to the whole-chain ratio: fit + 1–500 + 501–6000.

**B2, as amended:**
- **An exact smoke check before launch:** F and G run in one process at a small Mbase. G's
  `out_theta[k]` must equal F's `out_theta[2k]` bit for bit, and so must the other saved fields.
- **The rule, precisely:**
  - The statistic is the `rhat` column (rank-normalised split R-hat, max of bulk and folded).
  - It is taken over 4 chains × saved draws 501–2000 (burn = the first 25% of saved draws), for
    PATE and for PATU.
  - A rep is stuck if either is strictly above 1.1.
- **The window check:**
  - For each (rep, chain, estimand), |G-window mean − F mean| / F's `chain_sds` must be ≤ 0.25.
  - Any failure voids B2.
  - Failed or missing tasks are re-run. If some are still missing, B2 is reported as incomplete and
    no rule is applied.
- **The caveat, corrected.** G's post-burn-in sweeps (3001–12000) overlap F's selection window
  (1501–6000), which biases G toward staying stuck. L, by contrast, was not selected on its own
  path.
- **The pre-stated comparison with L.** L left 5 of these 28 reps stuck.
  - The rule passes if G is stuck in at most 14 of 28.
  - Also reported: a paired G vs L table and an exact one-sided McNemar test, with the alternative
    that G is stuck more often than L.
  - If that test gives p < 0.05, the result is read as "the hold may cost long-run mixing, or the
    selection overlap drives it". The user hears about it before the flip lands, and the
    unselected run below is recommended.
- **Scope.** All 100 n = 2000 reps under G would take about 2.2 h, which is over the 1 h line. It is
  offered to the user after B2, not run now.

**Order, as amended:**
- B2 runs on 7 processes. The harness and summary are committed before the launch, and the SHA is
  logged.
- A is implemented in a separate worktree during B2. Its full-suite time is measured only after B2,
  and A is merged only after B2 has finished.

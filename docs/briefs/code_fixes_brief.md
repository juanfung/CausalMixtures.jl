# Code fixes: `marginal` becomes the default model; five small bugs

Written 2026-12-15, after docs v1 (`docs/model_and_computation.md` v1.0, README at `23b22e2`).

The user approved, on 2026-12-14:
- making `model = "marginal"` with `scale_data = (true, true)` the keyword default of
  `InputParams`, through the gate (this brief, a critique, implementation, tests, an independent
  review);
- fixing the issues the docs phase found (handoff, "Code fixes" bullet).

No sampler's per-sweep update changes in this phase. A chain run with every setting given
explicitly must give the same draws as before, bit for bit.

## 1. The default model

**Spec.**
- `InputParams(; ...)` defaults become `model = "marginal"` and `scale_data = (true, true)`.
  The model-dependent defaults stay as they are, computed from the `model` keyword:
  `sigma_scale = :hier`, `collapsed_move = :all`, `burnin_hold = :auto` (500 in scope).
- The positional constructors do not change. That includes `InputParams(m, s, v)`, which keeps
  `model = "dpm"` and `burnin_hold = 0`, as the other positional forms keep their old behaviour.
- The `scale_data` default changes for every model. `InputParams(model = "dpm")` now scales the
  data. Say so in the upgrade note.
- Nothing else in `InputParams` changes. The struct does not change, so saved inputs still load.

**Callers.** Every keyword call that leaves out `model` or `scale_data` now behaves differently.
The critique counted 64 such keyword calls in `test/` (7 bare, 7 omit both, 3 omit `model`, 47
omit `scale_data`).
- `test/`: pin mechanically. Every call that runs a chain or `dpm_init` gets the old values
  written out: `model = "dpm"` where it omitted `model`, `scale_data = (false, false)` where it
  omitted `scale_data`. About 28 sites: test_phase1_fixes ×10, test_samplers ×5,
  test_collapsed_move:265-296 ×7, test_burnin_hold:143/145, test_sigma_scale:110,
  testdpm_init:13/20, test_phase1_followups:14. Do not judge whether a test "relies on" the
  default. Two assertions test the default itself and get new expected values:
  test_sigma_scale.jl:75 and test_collapsed_move.jl:244. List every change in the commit message.
- `bench/`: all 39 calls already set both, so no pins. Check this with a grep and say so.
- Make the default flip and its pins the last code commit, after sections 2-5, so the reviewer can
  check it in isolation.

**Tests (new testset in `test/testgibbsinput.jl` or a new `test/test_defaults.jl`).**
- `InputParams()` gives `model == "marginal"`, `scale_data == (true, true)`, `sigma_scale == :hier`,
  `collapsed_move == :all`, `burnin_hold === :auto`, and `hold_sweeps == 500`.
- `InputParams(model = "dpm")` gives `sigma_scale == :fixed`, `collapsed_move == :none`,
  `hold_sweeps == 0`, and `scale_data == (true, true)`.
- `InputParams(5, (false, false), false)` still gives `model == "dpm"`.
- Every field of `InputParams()` equals the same field of `InputParams(model = "marginal",
  scale_data = (true, true))`. (A chain comparison would add nothing: the inputs are identical.)

**Note for the upgrade text.** `p = InputParams(); p.model = "dpm"` now throws at `dpm_init`
(`src/dpm_init.jl:193`), because `sigma_scale` stays `:hier`, which `dpm` does not support. The
fix is to pass `model` to the constructor.

## 2. Save, load and combine

The current code is in `src/dpm_init.jl:344-451`.

**`dpm_combine_outputs(outputs::Dict)`** has three bugs:
1. It appends `out_data`, `out_dp`, `out_theta` and `out_labels` but not `out_hyper`, `out_sep` and
   `out_r`, so the combined output has mismatched lengths.
2. It sorts the batch keys as strings, so `"out-1001:2000"` sorts before `"out-1:1000"`.
3. It appends into the first batch, mutating the caller's data.

**Spec.**
- Sort batches by the first sweep number parsed from the key (`"out-<a>:<b>"`). A key that does
  not parse throws an `ArgumentError` naming it.
- Build a new `GibbsOut` with copied vectors. Do not mutate any input batch. Append all seven
  vectors.
- `thin` and `latent_thin` must match across batches; otherwise throw.
- Check each batch against its key: `out.sweep0 == a - 1` and `length(out.out_dp) * thin == b - a + 1`.
  Throw if either fails, naming the key. (Files saved with the old key formula can be wrong and
  still look contiguous; this catches them.)
- Batches must be contiguous: each batch's `a` is the previous batch's `b + 1`. Otherwise throw,
  because `effects` maps draws to sweeps through `sweep0` and a gap breaks that. Overlapping keys
  (`1:1000` and `1:2000`) throw with their own clear message. A missing first batch is fine (the
  user may have dropped burn-in); `sweep0` of the result is then the first remaining batch's
  `a - 1`.
- One batch also returns a new `GibbsOut` with copied vectors, not the object itself.

**`dpm_dump!`** saves `out` and then runs `M` more sweeps. That is its purpose ("dump and
continue"), but it is undocumented and there is no way to save without sampling.
- Add `dpm_save(state, input, out; fname = "out", dir = "./")`. It writes or appends to the file
  as `dpm_dump!` does now, runs no sweeps, and returns the file path. When appending it also
  refreshes `"input"` (today only `"state"` is refreshed, so a changed `params.M` leaves a stale
  input). It throws if `out` holds no sweeps (`batch_m == out.sweep0`, for example straight after
  `dpm_init`), since that would save M undefined entries.
- `dpm_dump!` becomes `dpm_save` followed by the continuation it has now. Its sampling and RNG use
  do not change. Add a docstring that says it saves and then runs `M` more sweeps.
- Fix the batch key. It is now `batch_m - M + 1 : batch_m`, which is wrong when `out` holds more
  than the last `M` sweeps (after `dpm!` appended to it). Use `out.sweep0 + 1 : batch_m`.
- Build the path with `joinpath(dir, fname * ".jld2")`, so `dir` works without a trailing slash.
  Apply the same to `dpm_load` and `dpm_load_state`.
- Call `warn_separated` after the continuation for `marginal`, as `dpm!` does.

**Exports.** Export `dpm_save`, `dpm_load`, `dpm_load_state` and `dpm_combine_outputs`.

**Tests (new `test/test_save_load.jl`, in a temp dir).** None of the package types has `==`.
Compare field by field, reusing `bh_snap` and `bh_outsnap` from `test/test_burnin_hold.jl:28-36`
(move them to `test/TestHelpers.jl` if that is cleaner). Keep chains tiny: marginal with M = 5,
`burnin_hold = 3`, `collapsed_adapt = 4`.
- Round trip: `dpm!`, `dpm_save`, `dpm_load` gives back `state`, `input` and `out` equal by
  `bh_snap`, `bh_outsnap` and the `InputParams` fields.
- The sequence `dpm!`, `dpm_dump!`, `dpm_dump!`, `dpm_save` gives keys `out-1:5`, `out-6:10`,
  `out-11:15`. As strings, `"out-11:15"` sorts before `"out-1:5"`, so this exercises the sort bug.
  `dpm_combine_outputs` puts them in sweep order, all seven vectors have length 15 / thin,
  `sweep0 == 0`, and the input batches are unchanged afterwards.
- The combined output equals one chain run for 15 sweeps with the same seed (same `rng` object
  passed through), by `bh_outsnap`. This holds because `M` only sets the loop length, the hold fit
  runs only at `batch_m == 0`, and adaptation follows the global sweep number
  (`test_burnin_hold.jl:294-318` already shows it for 5 + 5).
- `effects` runs on the combined output without a burn-in warning when `burn` covers the hold.
- A gap (drop the middle batch), an overlap, a `thin` mismatch and a key that disagrees with its
  batch's `sweep0` all throw.
- `dpm_save` right after `dpm_init` throws.
- `dpm_save` with `dir` lacking a trailing slash writes inside `dir`.

## 3. `rand_ppd` burn-in

`rand_ppd` uses every saved draw, including the held and adaptive sweeps that `effects` warns about.

**Spec.**
- Add `burn::Integer = 0` to every `rand_ppd` method. It drops the first `burn` saved draws, with
  the same meaning as in `effects`.
- Call `warn_burn_adapt`, so `rand_ppd` warns in the same cases `effects` does. Its message now
  starts with "effects:" (`src/effects.jl:214`); add a caller-name argument (default `"effects"`)
  so the `effects` message is unchanged.
- The varargs wrapper at `src/dpm_ppd.jl:195` must forward keywords (`kw...`).
- `burn = 0` gives the same draws as before, bit for bit (same RNG calls).
- `burn < 0` or `burn >= S` (S saved draws) throws an `ArgumentError`.
- Implementation is free. The simplest is a shallow sub-`GibbsOut` holding views or slices of the
  per-draw vectors from `burn + 1` on (`out_dp`, `out_theta`, `out_hyper`, `out_sep`, `out_r`;
  `sweep0` advanced by `burn * thin`). That keeps `rand_marginal`'s indexing of `out_hyper[m]` and
  `draw_R(out, input, m)` (`src/dpm_marginal.jl:787-792`) consistent without threading offsets.
  A shallow slice is acceptable; do not deep-copy the draws.

**Tests.** `burn = 0` equals the old output for each model. With `burn = b`, the result has
`S - b` columns and equals, with the same seed, the old `rand_ppd` run on a hand-built
sub-`GibbsOut` of draws `b + 1 : S` (as `bench/phase3_equivalence.jl:49-53` builds one, plus
`out_hyper` and `out_r`). The warning fires when `burn` is too small and not otherwise. `burn >= S`
throws.

## 4. `fmn` and α

`fmn` never updates α. The priors carry `alpha_shape = 2` by default, so a user can expect α to
be learned, and it is not. The finite-mixture conditional of α is not the Escobar–West one, so a
correct update needs its own step and a Geweke test. That is out of scope.

**Spec.** In `dpm_init`, when `model == "fmn"` and `alpha_shape != 0`, warn (once per
`dpm_init` call, no `maxlog`): α is held fixed at `prior_dp.alpha` for `fmn`; the Gamma prior is
not used; pass `alpha_shape = 0` to silence this. Change the README model table's `fmn` row
(README:210, now "Legacy.") to say α is fixed. The math document already does (§3.14).

**Tests.** The warning fires for `fmn` with the default priors and not with `alpha_shape = 0`.
`test/test_samplers.jl:42` runs `@test_nowarn dpm_init` for `fmn` with `alpha_shape = 2`: set
`alpha_shape = 0` in that test's priors. `fmn` ignores it, so its draws do not change.

## 5. The no-intercept message

Without an intercept in both formulas, `marginal` needs all three of `collapsed_move = :none`,
`slopes = :cluster` and `hierarchical = false`. Today the user gets one of two errors, each naming
only some of these (`DesignA`, `src/dpm_marginal.jl:95-96`; the collapsed-move check,
`src/dpm_init.jl:208-215`), so fixing one setting leads to the other error.

**Spec.** Add one check near the start of `dpm_init`, before `DesignA` is built, for `marginal`
only:
- if either formula lacks an intercept and any of the three settings needs one, throw an
  `ArgumentError` that names the settings that need one now and gives the full fix, for example:
  "Without an intercept in both formulas, model = "marginal" needs collapsed_move = :none,
  slopes = :cluster and hierarchical = false (now: collapsed_move = :all, slopes = :common,
  hierarchical = true)."
- When `collapsed_move == :all` is among the settings named, the message keeps the existing
  phrase "(the default for model = "marginal" since Phase 6e)", so the assertions at
  `test/test_collapsed_move.jl:276-279` still pass unchanged. Do not loosen them.
- `gaussian` is left alone: its existing check (`src/dpm_init.jl:208-215`) already names the one
  setting it needs, and its tests (`test_collapsed_move.jl:283-293`) stay as they are.
- Keep the two existing checks as they are, as backstops.

**Test.** For `marginal`, each combination of the three settings without an intercept throws, and
the message lists exactly the settings that need changing. All three set correctly runs.

## Out of scope

- The effects' approximation of G′ by `n_g0` draws from G0 (documented, math doc §4.1).
- An α update for `fmn`.
- `trace_ate`'s weights (a diagnostic; it ignores the new-cluster mass).
- Rerunning any bench script.

## Documentation

Follow the Style section of `docs/briefs/docs_v1_brief.md` (plain, specific, no bullet walls, not
AI-sounding). The reviewer checks it.
- **README:**
  - line 44's comment ("InputParams() defaults to "dpm"") and line 209's `dpm` row ("still the
    default of `InputParams()`");
  - `dpm_save`, `dpm_load` and `dpm_combine_outputs` in the saving section and the function table;
  - `rand_ppd(...; burn)`, including the burn-in text at lines 180-182;
  - the `fmn` row (§4);
  - a dated upgrade note (2026-12): the default model and `scale_data` changed; to get the old
    behaviour pass `model = "dpm", scale_data = (false, false)` to the constructor (not by setting
    `p.model` afterwards, which now throws); `dpm_combine_outputs` now keeps all fields and checks
    batch keys.
- **Math document:** line 86, which says the `scale_data` default is `(false, false)`;
  Appendix A's defaults table, including the `model` row (regenerate it from Julia as before); the
  header's pinned commit and Appendix B's line numbers for the files that changed; rerun
  `docs/checks/model_doc_checks.jl` (all must pass).
- **Source comments:** the `src/gibbsinput.jl` comment block on the defaults, and
  `src/simulation_utils.jl:144`.
- **Handoff:** a history row, and mark the "Code fixes" bullet done.

## Rules for the implementer

- Work in a worktree branched from `sampler-rewrite` at the brief's commit. Small commits, one per
  section, in the order 2, 3, 4, 5, 1, then docs. Never push.
- Commit trailer exactly:
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`
  `Claude-Session: https://claude.ai/code/session_01BCojx6TzNywCRbaWNXivA4`
- Python only through `uv run`; never bare `python`/`python3`.
- Ask the coordinator before changing any sampler update, prior or other default not named here.
- Run the full suite at the end (`julia --project -e 'using Pkg; Pkg.test()'`, about 6 min) and
  report pass/fail counts. Run every README julia block again (the docs-phase extractor) and report.

## Review (the gate)

An independent reviewer, fresh context, reads the diff and checks:
- bit-identity: explicit-settings chains unchanged (the reviewer runs a before/after comparison on
  `d43d05b` vs the branch for `marginal`, `dpm`, `gaussian`, `blocked`, `fmn`);
- every changed test caller is a pin, not a loosened assertion;
- the save/load/combine tests cover the three bugs;
- the docs read plainly and match the code.
Merge only on "approve" with all findings fixed.

## Plan critique (fresh context), as adopted

Verdict: ready after fixes. All findings are folded into the sections above.
1. The new no-intercept check would have pre-empted the collapsed-move message tests. It is now
   marginal-only and keeps the "default for model = "marginal"" phrase; gaussian is untouched.
2. No package type has `==`, so "equal" tests now compare field by field (`bh_snap`, `bh_outsnap`).
3. The batch sequence is spelled out (`dpm!`, two `dpm_dump!`, `dpm_save`), with tiny chains
   (M = 5) whose keys still trigger the string-sort bug. Equivalence to one chain is confirmed by
   the code (M sets loop length only; fit at `batch_m == 0`; adaptation on the global sweep).
4. The key `out.sweep0 + 1 : batch_m` is right for every way `out` is built. Added: `dpm_save`
   throws on an empty `out`; combine checks each batch against its key, rejects overlaps, and the
   "missing sweep0" fallback is dropped (JLD2 cannot rebuild such a `GibbsOut`).
5. `fmn` warning: the existing `@test_nowarn` (test_samplers.jl:42) sets `alpha_shape = 0`; the
   README row change is a doc edit.
6. `rand_ppd`: caller name in `warn_burn_adapt`'s message, `kw...` forwarding, `burn >= S` throws,
   a shallow sub-output is acceptable, and the reference is a hand-built sub-output.
7. Pin counts: 64 test calls, ~28 chain-running sites pinned mechanically, 2 default assertions
   updated, 0 bench pins.
8. Missed docs added: README:44, :209, :180-182; math doc :86 and Appendix A's `model` row;
   `simulation_utils.jl:144`; the `p.model = "dpm"` upgrade note.
9. Line numbers corrected.
10. `dpm_save` refreshes `"input"` when appending; §1's chain test replaced by a field comparison.
11. No split; the default flip is the last code commit.

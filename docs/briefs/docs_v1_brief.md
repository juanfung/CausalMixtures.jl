# Documentation v1: the math document and the README workflow

Written 2026-12-13. The user approved this phase ("docs, then coverage tiers"). No compute is
needed beyond running code examples. No defaults change.

## Inputs

- **The math document draft v0.2:** the artifact https://claude.ai/artifact/D7LBHzy5uXxo6q9teqnWoU.
  Its `.md` source has been downloaded to the coordinator's scratchpad.
  - It is outdated: it predates R2's shift fix, R3, the hierarchical intercepts, the learned Σ
    scale, the collapsed move, the hold, and every validation phase.
  - It carries **[verify]** and **[planned]** marks.
- **The code at HEAD of `sampler-rewrite` is ground truth.** Whenever the document and the code
  disagree, the document is wrong. If the code looks wrong, report it; do not "fix" the document to
  match an intended behaviour.
- **History:**
  - `docs/COORDINATOR_HANDOFF.md` §4–5;
  - `bench/phase*.md`;
  - `docs/briefs/*.md` (the critique sections supersede the rest);
  - `docs/sampler_review.md`, `docs/priors.md`, `docs/implementation_plan.md`.

## Deliverables

### D1. Commit v0.2 as it is

Save it as `docs/model_and_computation.md`, unchanged, in its own commit. That way every later
change can be reviewed as a diff.

### D2. Update it to v1.0

Keep the structure where it still fits: notation, model, priors, computation, estimands,
validation, references. Write Quarto-friendly Markdown with GitHub `$…$` / `$$…$$` math. The user
will convert it to LaTeX for a paper, so write it as paper prose, not as a changelog. Put phase
history in at most one short "provenance" paragraph per section, with bench citations.

**For each item, give:**
- the exact formula or algorithm as implemented, with a `src/file.jl:line` citation;
- the validity argument: Gibbs, partially collapsed Gibbs (with the ordering condition), MH (with
  the ratio), or burn-in only;
- the default, and the `InputParams` field that controls it.

**Priors (§2):**
- **The learned Σ scale** (`sigma_scale = :hier`): the prior on r (`r_shape`, `r_rate`), how r
  enters the base measure, and its update step. Explain `:fixed` and `r = :auto`.
- **The hierarchical intercepts:** a_j ~ N(m, diag τ²), with the hyperpriors on m and τ².
  Include `sd_intercept_d` (default 0.5) and why it was kept (6c, 6d).
- **§2.3's [verify]:** the degrees of freedom of the IW partition. Phase 4f confirmed ν_Ω = ρ.
  Re-derive it and state it with the convention spelled out.

**Computation (§3):**
- **Correct R2** to the implemented form, including the shift.
- **R3:** implemented, off by default. Give its result and validity.
- **§3.8 intercept hyperparameters:** implemented; this is the default.
- **The ridge block and `sigma23_step`**, as options.
- **New: the collapsed observed-data move** (option D, `collapsed_move`, default `:all` for marginal
  and gaussian).
  - the target, with what is integrated out;
  - the proposal, the MH ratio and the steps;
  - the `:outcome` and `:all` variants;
  - the adaptation during sweeps 1..`collapsed_adapt`: why it is not π-invariant, and the burn-in
    rule;
  - the no-intercept restriction for gaussian.
- **New: the burn-in hold** (`burnin_hold = :auto`, 500 in scope).
  - What is held, and the one-cluster fit.
  - Why the stationary distribution is untouched: for sweeps > H the kernel is the standard one,
    so the hold only shapes the start of the chain.
  - The scope.
- **§3.9 one sweep:** the order of steps exactly as in the code, with the default path and the
  optional steps marked.
- **§3.10 the other samplers:** `gaussian` (k = 1), `blocked`, `dpm`, `fmn`, each with its current
  status.

**Estimands (§4):**
- **§4.1:** PATE, PATT and PATU per draw, exactly as `effects` computes them: population vs sample,
  the role of `n_g0`, label invariance, the original y scale.
- **§4.2:** the predictive distribution of individual gains, as implemented.
- **§4.3:** Fréchet–Makarov bounds on the distribution of y1 − y0.
  - Re-derive the bounds and state them correctly, with a reference. This resolves the [verify].
  - Mark them **[planned]**: they are not implemented.
  - Keep the σ23 sensitivity tool as [planned].

**Validation (§5):** a compact account with citations to bench files, not a re-telling.
- Geweke tests: the configurations, the harness, the planted bugs.
- Coverage tier 1, then 6d.
- Mixing: 4g, 6e, 6f and Phase 7.
- **Known limitations:**
  - PATT under-coverage and bias on mixture data (6c, 6d);
  - mixing at n ≈ 2000 (the guidance: the hold plus about 2× the sweeps);
  - weak instruments;
  - coverage tiers 2–4 not yet run.

**A defaults table:** every `InputParams` field, its default, and where it was decided (phase and
bench file).

**References:**
- Check every page number and bibliographic detail against a reliable source, by web search.
- Anything that cannot be confirmed stays marked `[verify: …]`. Do not guess.
- Add references for the collapsed move's ingredients and for Makarov.

**Marks:** no [verify] may remain, except unconfirmable reference details. No [planned] may remain
on anything that is implemented.

### D3. The README

**Rewrite "Quick Reference - Working Workflow" as the recommended workflow at HEAD:**
- data;
- formulas and `RawData`;
- the default priors with `scale_data = (true, true)`;
- `InputParams` with the defaults, showing only what a user should set;
- several chains with explicit RNGs;
- the burn-in rule (it must cover max(`collapsed_adapt`, the hold));
- the run length, including the n ≈ 2000 guidance;
- `effects` and `effects_summary`;
- diagnostics: R-hat, ESS and the separated share;
- saving and loading.

**Every README code block must run.** Extract the blocks into a script and run them at a small M,
and report the result. A block that cannot run as written, such as one needing real data, is
marked as a sketch in the text.

**"Sampler Status":** condense it to the current defaults and options. Point to the math document
for the method. Keep the upgrade notes, which users need. Fix the obvious typos, for example
"integreation".

### D4. The stale documents

Do not rewrite `docs/implementation_plan.md`, `docs/sampler_review.md` or `docs/priors.md`. Give
each a 2–3 line status header saying what it was, that it is historical, and where the current
account is.

### D5. The handoff

- Point §3 and §10 at `docs/model_and_computation.md` as the current math reference, with the
  artifact now secondary.
- Add a row for this phase.
- Update the "after 4g" list.

## Rules for the implementer

- Code examples may run Julia. Never use bare python or python3.
- Make small commits, with the session trailer. Do not push.
- Do not modify `src/` or `test/`. If writing the document exposes a likely code bug or a
  mismatch, list it in the hand-back with file:line.
- Hand back:
  - the commits;
  - a list of every formula that changed from v0.2 and why;
  - the code-vs-document checks you made;
  - the status of each reference (confirmed, with its source, or still [verify]);
  - the README-block run log;
  - any suspected code issue.

## Review (the gate)

An independent fresh-context reviewer:
- checks every formula and algorithm statement in D2 against `src/`, independently;
- checks the validity arguments;
- spot-checks the references;
- re-runs the README blocks.

Findings come back as MUST-FIX, SHOULD-FIX or NIT.

## After

The coordinator offers the user a republish of the math-document artifact from the repository
copy. It is not published without asking.

## Style (the user's requirement: simple, straightforward, helpful, and not obviously AI-written)

This binds every deliverable. The reviewer checks it as strictly as the math.

**Voice and structure:**
- Write like a careful statistician writing a methods section and a package README: plain,
  direct, specific.
- Explain in prose paragraphs. Use a list only for things that really are a list (steps in order,
  options, files). Use a table only for lookup (defaults, results).
- Do not add a bold label at the head of every bullet. Use bold rarely, for a term defined in that
  sentence or a real warning.
- Short sentences. One idea each. Define a symbol when it first appears, then use it.
- Prefer the concrete: say what the code does, with the number, the field name or the file. "The
  move adapts its proposal during the first 1000 sweeps; discard them" beats a general statement
  about adaptation.
- Lead with what a user needs to do. Put the background after it, briefly, or leave it out.

**Cut:**
- filler and hedges: "it is worth noting", "importantly", "crucially", "note that", "in order
  to", "essentially", "simply";
- inflated words: "robust", "seamless", "comprehensive", "leverage", "delve", "powerful", "key"
  (as an adjective), "ensure", "facilitate", "a wide range of";
- summaries that restate the section ("In summary…", "Overall…"), and introductions that announce
  what is coming;
- triplets used for rhythm, rhetorical questions, and exclamation marks;
- emoji;
- headings that hold one sentence;
- em-dash chains (at most one dash per paragraph);
- marketing ("state-of-the-art", "makes it easy to");
- phase history in the main text. It goes in the short provenance notes or in the bench files.

**Length:**
- The math document should be no longer than it needs to be for a reader to reimplement the
  sampler. Aim for about the length of v0.2 plus the new sections, not double it.
- The README workflow should fit on about two screens, with code first and a sentence or two
  around each block.

**Test before handing back:** read each section aloud in your head. If a sentence would sound odd
from a person explaining their own package to a colleague, rewrite it. In the hand-back, list
three passages you cut or rewrote for style.

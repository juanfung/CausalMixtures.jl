# bench/phase7_confirm.jl -- Phase 7 stages 4-5: the confirmation run of the burn-in hold (F6) with a
# 2x M arm (docs/briefs/phase7_f6_brief.md, its "Plan critique, as adopted" section superseding).
#
# Arms (all the current marginal defaults, collapsed_move = :all, sd_intercept_d = 0.5, and 6d's
# settings otherwise: 4 chains, M = 6000, thin = 3, the first 25% of saved draws dropped, n_g0 = 5):
#   D  the current default, burnin_hold = 0. Not run in phase=main: 6d's arm-D rows are reused
#      (bench/phase6d.shard*.csv). Run in phase=check (reps 1-3 of every cell, 18 tasks), which must
#      match 6d bit for bit (bench/phase7_confirm_check.jl), and in phase=smoke.
#   F  D plus burnin_hold = 500 (key hold=), on all six 6d cells; the gaussian cells trimmed to
#      reps 1-50, the others at 6d's reps.
#   L  D with M = 12000, thin = 6 (2000 saved draws, the first 25% = 3000 sweeps dropped), on the
#      two mixture n = 2000 cells. L's sweeps 1-6000 are D's chain exactly (same seed and kernel;
#      saving draws takes no random numbers), so L also records D's trap statistics from its saved
#      draws in sweeps M/4 + 1 .. M (1501-6000; with thin 6 the draws at sweeps 1506, ..., 6000):
#      per-chain mean and sd of PATE / PATT / PATU, per-chain mean separated share, and the R-hat
#      over that window. Those effects use their own RNG, Xoshiro(seed + 1000ch + 500), after the
#      chain's own effects, so they do not change anything else in the row.
#   G  (Phase 7 stage 6, check B2: docs/briefs/phase7_flip_brief.md, its adopted plan critique
#      superseding) F with M = 12000, thin = 6: burnin_hold = HOLD and 2x M, run only in phase=fl
#      on the reps of a rep list (bench/phase7_fl_reps.jl: the n = 2000 reps F leaves stuck). G's
#      sweeps 1-6000 are F's chain exactly (dpm_init does not depend on M, the fit's draw comes
#      before sweep 1 in both, saving draws takes no random numbers, the hold and the adaptation are
#      keyed on the sweep number), so G records F's window statistics exactly as L records D's
#      (win_means, win_sds, win_sep, win_rhat over sweeps M/4 + 1 .. M). bench/phase7_fl_check.jl
#      checks the equality bit for bit at a small M before the launch.
#
# Cells (diagnostic = true, iv = 1.0), seeds exactly bench/phase6d.jl's (so all arms are paired by
# rep and chain seed): cellkey = "sc|n|r2|iv|hier|diagnostic"; seed = Int(hash((cellkey, rep,
# 20261126)) % typemax(Int32)); data from Xoshiro(seed); per chain one crng = Xoshiro(seed + 1000ch)
# used by dpm_init, dpm! and effects, in that order.
#
#   OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase7_confirm.jl phase=check|main|smoke|fl shard=i/K
#   keys: phase=main  out=bench/phase7_confirm.csv (check: bench/phase7_confirm_check.csv; smoke:
#         bench/phase7_confirm_smoke.csv; fl: bench/phase7_fl.csv)  shard=1/1  M=6000 draws=2000
#         chains=4 n_g0=5 hold=500  cells=all (or a comma list of indices 1-6)
#         reps=bench/phase7_fl_reps.csv (phase=fl only: the rep list, header `cell,rep`, cell an
#         index into CELLS below)
#   phase=smoke: rep 1 of every cell, arms D and F, and L on the n = 2000 cells (use a small M).
#   phase=fl: arm G on every (cell, rep) of the rep list (cells restricted by cells=).
# Output: <out>.shard<i>.csv, one row per (cell, rep, arm, estimand): bench/phase6d.jl's columns
# (so a D row can be compared with 6d's), then hold, M_run, thin_run, chain_sds (posterior sd per
# chain, ";"-joined), and for L and G: win_means, win_sds, win_sep, win_rhat (the window of D or F;
# "NA" otherwise).
# Library use (bench/phase7_fl_check.jl): with `const PHASE7_CONFIRM_LIB = true` defined in Main
# before include, only the definitions run: no task list, no output file, no compile run, no tasks.
# Resumable: (cellkey, rep, arm) triples already in <out>.csv or <out>.shard<i>.csv are skipped.
# One write per task; a failed task prints a FAILED line with its context and the run goes on;
# InterruptException is rethrown. A compile run (every code path once on small data, own RNGs,
# nothing written) comes first.
using CausalMixtures, Random, Statistics, Printf, Logging
const CM = CausalMixtures

const LIB = isdefined(Main, :PHASE7_CONFIRM_LIB) && Main.PHASE7_CONFIRM_LIB === true
const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
phase = get(ARGD, "phase", "main")
phase in ("main", "check", "smoke", "fl") || error("phase must be main, check, smoke or fl")
outfile = get(ARGD, "out", phase == "main" ? "bench/phase7_confirm.csv" : phase == "fl" ? "bench/phase7_fl.csv" :
                           "bench/phase7_confirm_$phase.csv")
repsfile = get(ARGD, "reps", "bench/phase7_fl_reps.csv")
shard, nshard = parse.(Int, split(get(ARGD, "shard", "1/1"), "/"))
const M = parse(Int, get(ARGD, "M", "6000"))
const NDRAWS = parse(Int, get(ARGD, "draws", "2000"))
const CHAINS = parse(Int, get(ARGD, "chains", "4"))
const N_G0 = parse(Int, get(ARGD, "n_g0", "5"))
const HOLD = parse(Int, get(ARGD, "hold", "500"))
const SEED0 = 20261126
const DIAGNOSTIC = true
const IV = 1.0
const SDD = 0.5

## (scenario, n, r2, reps of arm F), 6d's cells and order; gaussian cells trimmed to 50 reps
const CELLS = [(:mixture, 500, 0.5, 100), (:mixture, 500, 0.95, 150), (:gaussian, 500, 0.5, 50),
               (:gaussian, 500, 0.95, 50), (:mixture, 2000, 0.95, 60), (:mixture, 2000, 0.5, 40)]
cellidx = haskey(ARGD, "cells") && ARGD["cells"] != "all" ? parse.(Int, split(ARGD["cells"], ",")) : collect(eachindex(CELLS))
## arm => (burnin_hold, M multiplier); thin scales with M, so every arm saves NDRAWS draws per chain
const ARMS = Dict("D" => (0, 1), "F" => (HOLD, 1), "L" => (0, 2), "G" => (HOLD, 2))
## the 2x M arms, which also record the window statistics of their 1x M arm (L: D's, G: F's)
const WINARMS = ("L", "G")
isL(ci) = CELLS[ci][1] == :mixture && CELLS[ci][2] == 2000

cellkey(sc, n, r2) = join(string.((sc, n, r2, IV, "hier")), "|") * "|$DIAGNOSTIC"
repseed(ck, rep) = Int(hash((ck, rep, SEED0)) % typemax(Int32))

base = replace(outfile, r"\.csv$" => "")
nshard > 1 && (outfile = "$(base).shard$(shard).csv")

const HEADER = "scenario,n,r2,iv,prior,diagnostic,rep,seed,estimand,mean,lo,hi,width,pop_truth,sample_truth," *
               "cover_pop,cover_sample,bias_pop,bias_sample,rhat,ess_bulk,sep_share,k_mean,r1,r0,first_stage_F,secs," *
               "k5_mean,r1_post,r0_post,r1_data,r0_data,arm,sdd,move,chain_means,chain_sep,acc,lambda," *
               "hold,M_run,thin_run,chain_sds,win_means,win_sds,win_sep,win_rhat"
const NCOL = length(split(HEADER, ","))

if !LIB   # (library use: definitions only, see the header)
    ## finished (cellkey, rep, arm) from this run's files (exact names)
    done = Set{Tuple{String,Int,String}}()
    dir, bn = dirname(base), basename(base)
    for f in readdir(isempty(dir) ? "." : dir; join=true)
        occursin(Regex("^" * bn * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
        for line in Iterators.drop(eachline(f), 1)
            fl = split(line, ",")
            length(fl) == NCOL || continue
            push!(done, (join(fl[1:6], "|"), parse(Int, fl[7]), String(fl[33])))
        end
    end

    ## tasks. main: L first, then F at n = 2000, then F at n = 500 (longest first, so the static
    ## round-robin shards end at about the same time); rep-major within each cell
    alltasks = Tuple{Int,Int,String}[]
    if phase == "check"
        for ci in cellidx
            append!(alltasks, [(ci, rep, "D") for rep in 1:3])
        end
    elseif phase == "smoke"
        for ci in cellidx
            append!(alltasks, [(ci, 1, a) for a in (isL(ci) ? ("D", "F", "L") : ("D", "F"))])
        end
    elseif phase == "fl"
        ## arm G on the rep list, in the file's order (cells restricted by cells=)
        ls = readlines(repsfile)
        strip(ls[1]) == "cell,rep" || error("$repsfile: header must be cell,rep, got $(ls[1])")
        for l in ls[2:end]
            isempty(strip(l)) && continue
            ci, rep = parse.(Int, split(l, ","))
            isL(ci) || error("$repsfile: cell $ci is not a mixture n = 2000 cell")
            1 <= rep <= CELLS[ci][4] || error("$repsfile: rep $rep out of range for cell $ci")
            ci in cellidx && push!(alltasks, (ci, rep, "G"))
        end
        length(unique(alltasks)) == length(alltasks) || error("$repsfile: duplicate (cell, rep)")
    else
        for ci in cellidx
            isL(ci) && append!(alltasks, [(ci, rep, "L") for rep in 1:CELLS[ci][4]])
        end
        for ci in sort(cellidx; by=ci -> -CELLS[ci][2])
            append!(alltasks, [(ci, rep, "F") for rep in 1:CELLS[ci][4]])
        end
    end
    key(t) = (cellkey(CELLS[t[1]][1:3]...), t[2], t[3])
    tasks = [t for (k, t) in enumerate(alltasks) if (k - 1) % nshard == shard - 1 && !(key(t) in done)]
    isfile(outfile) || open(io -> println(io, HEADER), outfile, "w")
    println("phase7_confirm ($phase): $(length(alltasks)) tasks, $(length(tasks)) to run in shard $shard/$nshard -> $outfile ",
            "(M = $M, draws = $NDRAWS, chains = $CHAINS, hold = $HOLD)")
    flush(stdout)

    ## fill the simulator's caches (population truth per DGP), as bench/phase6d.jl
    for ci in cellidx
        sc, n, r2, _ = CELLS[ci]
        simulate_selection(10 * 7 * 20; scenario=sc, r2=r2, iv=IV, diagnostic=DIAGNOSTIC, rng=Xoshiro(1))
    end
end

## the run's parameters for an arm (bench/phase6d.jl's, plus burnin_hold)
function arm_params(arm::AbstractString, Mbase::Integer, ndraws::Integer)
    hold, mult = ARMS[arm]
    Mr = mult * Mbase
    return CM.InputParams(M=Mr, thin=mult * max(1, Mbase ÷ ndraws), scale_data=(true, true), verbose=false,
                          model="marginal", slopes=:common, hierarchical=true, sigma_scale=:hier,
                          collapsed_move=:all, collapsed_steps=1, collapsed_adapt=1000, burnin_hold=hold)
end

## the first S saved draws of an output (no latent draws are saved here)
head_out(out::CM.GibbsOut, S::Integer) = CM.GibbsOut(out.out_data[1:0], out.out_dp[1:S], out.out_theta[1:S], out.out_labels[1:0],
                                                    out.out_hyper[1:S], out.out_sep[1:S], out.out_r[1:S], out.thin,
                                                    out.latent_thin, out.sweep0)

## L and G only: the saved draws of the 2x M chain in its 1x M arm's (D's, F's) post-burn-in window,
## sweeps Mbase/4 + 1 .. Mbase
function window_effects(out::CM.GibbsOut, input, Mbase::Integer, wrng)
    t = out.thin
    S = Mbase ÷ t                       # last draw at or before sweep Mbase
    s1 = cld(Mbase ÷ 4 + 1, t)          # first draw at or after sweep Mbase/4 + 1
    h = head_out(out, S)
    e = CM.effects(h, input; rng=wrng, burn=s1 - 1, n_g0=N_G0)
    return e, mean(out.out_sep[s1:S])
end

## append a task's rows in one write; if the file does not end with a newline (a last line truncated
## by a killed process), start on a new line, so the partial line stays alone and is skipped by the
## readers (wrong column count) and by the resume scan
function append_rows(file::AbstractString, rows::Vector{String})
    lead = ""
    if isfile(file) && filesize(file) > 0
        lb = open(io -> (seekend(io); skip(io, -1); read(io, UInt8)), file)
        lb == UInt8('\n') || (lead = "\n")
    end
    open(io -> print(io, lead * join(rows, "\n") * "\n"), file, "a")
end

f6(x) = @sprintf("%.6f", x)
f4(x) = @sprintf("%.4f", x)
jn(v, f) = join([f(x) for x in v], ";")

## one chain of a task: the arm's params, crng = Xoshiro(seed + 1000ch), dpm_init and dpm! on crng.
## Returns crng too, which the task's effects then use (and bench/phase7_fl_check.jl compares F and G
## through this function)
function run_chain(raw, priors_, arm::AbstractString, Mbase::Integer, ndraws::Integer, seed::Integer, ch::Integer)
    p = arm_params(arm, Mbase, ndraws)
    crng = Xoshiro(seed + 1000ch)
    st, input, out = CM.dpm!(CM.dpm_init(raw, priors_, p; rng=crng)...; rng=crng)
    return st, input, out, crng, p
end

function run_task(ci, rep, arm; Mbase::Integer=M, ndraws::Integer=NDRAWS, chains::Integer=CHAINS, write::Bool=true,
                  ncell::Integer=CELLS[ci][2])
    sc, _, r2, _ = CELLS[ci]
    n = ncell
    hold, mult = ARMS[arm]
    ck = cellkey(sc, CELLS[ci][2], r2)
    seed = repseed(ck, rep)
    effs, seps, ks, k5s, rp = CM.Effects[], Float64[], Float64[], Float64[], Vector{Float64}[]
    chsep, acc, lam = Float64[], Float64[], Float64[]
    weffs, wsep = CM.Effects[], Float64[]
    local s, R, rdata, e, p
    t = @elapsed begin
        rng = Xoshiro(seed)
        s = simulate_selection(n; scenario=sc, r2=r2, iv=IV, diagnostic=DIAGNOSTIC, rng=rng)
        raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
        priors_ = setup_default_priors(raw; sd_intercept_d=SDD)
        R = priors_.prior_theta.prior_Sigma.R
        rdata = auto_sigma_scale(raw).r
        for ch in 1:chains
            st, input, out, crng, p = run_chain(raw, priors_, arm, Mbase, ndraws, seed, ch)
            b = length(out.out_dp) ÷ 4
            push!(effs, CM.effects(out, input; rng=crng, burn=b, n_g0=N_G0))
            sp = out.out_sep[(b + 1):end]
            append!(seps, sp); push!(chsep, mean(sp))
            append!(ks, [count(>(0), dp.njs) for dp in out.out_dp[(b + 1):end]])
            append!(k5s, [count(>=(0.05n), dp.njs) for dp in out.out_dp[(b + 1):end]])
            append!(rp, out.out_r[(b + 1):end])
            a = collapsed_acceptance(st)
            push!(acc, a.rate); push!(lam, a.lambda)
            if arm in WINARMS
                we, ws = window_effects(out, input, Mbase, Xoshiro(seed + 1000ch + 500))
                push!(weffs, we); push!(wsep, ws)
            end
        end
        e = CM.effects_summary(effs)
    end
    ew = arm in WINARMS ? CM.effects_summary(weffs) : nothing
    fm(v) = isempty(v) ? "NaN" : f4(mean(v))
    rows = String[]
    for (est, ptruth, struth) in ((:pate, s.truth.population.pate, s.truth.sample.ate),
                                  (:patt, s.truth.population.patt, s.truth.sample.att),
                                  (:patu, s.truth.population.patu, s.truth.sample.atu))
        v = getfield(e, est)
        lo, hi = v.q[1], v.q[3]
        cm = jn([mean(getfield(x, est)) for x in effs], f6)
        csd = jn([std(getfield(x, est)) for x in effs], f6)
        wm = arm in WINARMS ? jn([mean(getfield(x, est)) for x in weffs], f6) : "NA"
        wsd = arm in WINARMS ? jn([std(getfield(x, est)) for x in weffs], f6) : "NA"
        wsp = arm in WINARMS ? jn(wsep, f4) : "NA"
        wrh = arm in WINARMS ? f4(getfield(ew, est).rhat) : "NA"
        push!(rows, join(Any[sc, CELLS[ci][2], r2, IV, "hier", DIAGNOSTIC, rep, seed, est,
                             f6(v.mean), f6(lo), f6(hi), f6(hi - lo),
                             f6(ptruth), f6(struth), Int(lo < ptruth < hi), Int(lo < struth < hi),
                             f6(v.mean - ptruth), f6(v.mean - struth),
                             f4(v.rhat), @sprintf("%.1f", v.ess_bulk), f4(mean(seps)),
                             @sprintf("%.3f", mean(ks)), f4(R[2, 2]), f4(R[3, 3]),
                             @sprintf("%.1f", s.info.first_stage_F), @sprintf("%.1f", t),
                             @sprintf("%.3f", mean(k5s)),
                             isempty(rp) ? "NaN" : f4(mean(x[1] for x in rp)),
                             isempty(rp) ? "NaN" : f4(mean(x[2] for x in rp)),
                             f4(rdata[1]), f4(rdata[2]),
                             arm, SDD, :all, cm, jn(chsep, f4), fm(acc), fm(lam),
                             hold, p.M, p.thin, csd, wm, wsd, wsp, wrh], ","))
    end
    length(split(rows[1], ",")) == NCOL || error("row has $(length(split(rows[1], ","))) columns, header $NCOL")
    write && append_rows(outfile, rows)   # one write per task
    @printf("done %s rep %d arm %s (%.0f s): PATE R-hat %.3f, PATU R-hat %.3f\n", ck, rep, arm, t, e.pate.rhat, e.patu.rhat)
    flush(stdout)
    return rows
end

if !LIB   # (library use: definitions only, see the header)
    ## compile run: every code path (arms D, F with the hold and L with its window; phase=fl: G with
    ## its window, and D) once on small data, with the task's own seeds (nothing written; the RNGs are
    ## local to the task)
    let t0 = time()
        redirect_stdout(devnull) do; with_logger(NullLogger()) do
            for (ci, arm) in (phase == "fl" ? ((5, "G"), (3, "D")) : ((5, "F"), (5, "L"), (3, "D")))
                run_task(ci, 1, arm; Mbase=24, ndraws=8, chains=2, write=false, ncell=200)
            end
        end end
        @printf("compile run done (%.0f s)\n", time() - t0)
        flush(stdout)
    end

    for (ci, rep, arm) in tasks
        try
            run_task(ci, rep, arm)
        catch err
            err isa InterruptException && rethrow()
            bt = catch_backtrace()
            fr = join([sprint(show, f) for f in stacktrace(bt)[1:min(3, end)]], " <- ")
            println("FAILED $(cellkey(CELLS[ci][1:3]...)) rep $rep arm $arm (seed $(repseed(cellkey(CELLS[ci][1:3]...), rep))): ",
                    sprint(showerror, err), " at ", fr)
            flush(stdout)
        end
    end
    println("phase7_confirm ($phase): finished")
end

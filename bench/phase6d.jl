# bench/phase6d.jl -- Phase 6d: sd_intercept_d x collapsed_move factorial coverage run
# (docs/briefs/phase6d_brief.md).
#
# Arms: C = (sd_intercept_d 0.5, :none), D = (0.5, :all), H = (1, :none), HD = (1, :all).
# Cells (diagnostic = true, iv = 1.0) and reps:
#   mixture 500 0.5 (100), mixture 500 0.95 (150), mixture 2000 0.95 (60), mixture 2000 0.5 (40),
#   gaussian 500 0.5 (100), gaussian 500 0.95 (100).
# Arm C reuses tier 1's :hier rows (bench/coverage_tier1_n*.shard*.csv) for reps 1-100; it is run
# here only for reps > 100 and, in phase=check, for reps 1-3 of every cell (which must reproduce
# tier 1 bit for bit: bench/phase6d_check.jl).
#
# Seeds exactly as bench/coverage.jl (tier 1): cellkey = "sc|n|r2|iv|hier|diagnostic" with r2, iv
# Float64; seed = Int(hash((cellkey, rep, 20261126)) % typemax(Int32)); data from Xoshiro(seed); per
# chain one crng = Xoshiro(seed + 1000ch) used by dpm_init, dpm! and effects, in that order. The
# seeds do not depend on the arm (common random numbers).
#
# Settings (explicit): model = "marginal", slopes = :common, hierarchical = true, sigma_scale = :hier,
# collapsed_steps = 1, collapsed_adapt = 1000; priors setup_default_priors(raw; sd_intercept_d = s)
# (C3 otherwise); 4 chains x M = 6000, thin = M / draws (2000 saved draws per chain), first 25%
# dropped, effects(...; n_g0 = 5).
#
#   OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase6d.jl phase=check|main shard=i/K
#   keys: phase=main (check: arm C reps 1-3 of every cell only)  out=bench/phase6d.csv  shard=1/1
#         M=6000 draws=2000 chains=4 n_g0=5  cells=all (or a comma list of indices 1-6)
#   phase=smoke: rep 1 of every cell, all four arms (for a quick end-to-end test with small M).
# Output: <out>.shard<i>.csv, one row per (cell, rep, arm, estimand); tier 1's columns, then arm,
# sdd, move, chain means (";"-joined, chain order), chain separated shares (";"-joined), move
# acceptance and lambda (means over chains; NaN for :none). Resumable: (cellkey, rep, arm) triples
# already in <out>.csv or <out>.shard<i>.csv are skipped.
using CausalMixtures, Random, Statistics, Printf
const CM = CausalMixtures

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
phase = get(ARGD, "phase", "main")
phase in ("main", "check", "smoke") || error("phase must be main, check or smoke")
outfile = get(ARGD, "out", phase == "main" ? "bench/phase6d.csv" : "bench/phase6d_$phase.csv")
shard, nshard = parse.(Int, split(get(ARGD, "shard", "1/1"), "/"))
M = parse(Int, get(ARGD, "M", "6000"))
ndraws = parse(Int, get(ARGD, "draws", "2000"))
chains = parse(Int, get(ARGD, "chains", "4"))
n_g0 = parse(Int, get(ARGD, "n_g0", "5"))
const SEED0 = 20261126
const DIAGNOSTIC = true
const IV = 1.0

## (scenario, n, r2, reps), in run order: n = 500 first
const CELLS = [(:mixture, 500, 0.5, 100), (:mixture, 500, 0.95, 150), (:gaussian, 500, 0.5, 100),
               (:gaussian, 500, 0.95, 100), (:mixture, 2000, 0.95, 60), (:mixture, 2000, 0.5, 40)]
cellidx = haskey(ARGD, "cells") && ARGD["cells"] != "all" ? parse.(Int, split(ARGD["cells"], ",")) : collect(eachindex(CELLS))
const ARMS = Dict("C" => (0.5, :none), "D" => (0.5, :all), "H" => (1.0, :none), "HD" => (1.0, :all))
const TIER1_REPS = 100

cellkey(sc, n, r2) = join(string.((sc, n, r2, IV, "hier")), "|") * "|$DIAGNOSTIC"

base = replace(outfile, r"\.csv$" => "")
nshard > 1 && (outfile = "$(base).shard$(shard).csv")

const HEADER = "scenario,n,r2,iv,prior,diagnostic,rep,seed,estimand,mean,lo,hi,width,pop_truth,sample_truth," *
               "cover_pop,cover_sample,bias_pop,bias_sample,rhat,ess_bulk,sep_share,k_mean,r1,r0,first_stage_F,secs," *
               "k5_mean,r1_post,r0_post,r1_data,r0_data,arm,sdd,move,chain_means,chain_sep,acc,lambda"

## finished (cellkey, rep, arm) from this run's files (exact names)
done = Set{Tuple{String,Int,String}}()
dir, bn = dirname(base), basename(base)
for f in readdir(isempty(dir) ? "." : dir; join=true)
    occursin(Regex("^" * bn * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
    for line in Iterators.drop(eachline(f), 1)
        fl = split(line, ",")
        length(fl) < 33 && continue
        push!(done, (join(fl[1:6], "|"), parse(Int, fl[7]), String(fl[33])))
    end
end

## tasks: rep-major within each cell, arms adjacent
alltasks = Tuple{Int,Int,String}[]
for ci in cellidx
    sc, n, r2, reps = CELLS[ci]
    if phase == "check"
        append!(alltasks, [(ci, rep, "C") for rep in 1:3])
    elseif phase == "smoke"
        append!(alltasks, [(ci, 1, a) for a in ("C", "D", "H", "HD")])
    else
        for rep in 1:reps
            rep > TIER1_REPS && push!(alltasks, (ci, rep, "C"))
            append!(alltasks, [(ci, rep, a) for a in ("D", "H", "HD")])
        end
    end
end
key(t) = (cellkey(CELLS[t[1]][1:3]...), t[2], t[3])
tasks = [t for (k, t) in enumerate(alltasks) if (k - 1) % nshard == shard - 1 && !(key(t) in done)]
isfile(outfile) || open(io -> println(io, HEADER), outfile, "w")
println("phase6d ($phase): $(length(alltasks)) tasks, $(length(tasks)) to run in shard $shard/$nshard -> $outfile")
flush(stdout)

## fill the simulator's caches (population truth per DGP), as coverage.jl
for ci in cellidx
    sc, n, r2, _ = CELLS[ci]
    simulate_selection(10 * 7 * 20; scenario=sc, r2=r2, iv=IV, diagnostic=DIAGNOSTIC, rng=Xoshiro(1))
end

function run_task(ci, rep, arm)
    sc, n, r2, _ = CELLS[ci]
    sdd, move = ARMS[arm]
    ck = cellkey(sc, n, r2)
    seed = Int(hash((ck, rep, SEED0)) % typemax(Int32))
    effs, seps, ks, k5s, rp = CM.Effects[], Float64[], Float64[], Float64[], Vector{Float64}[]
    chsep, acc, lam = Float64[], Float64[], Float64[]
    local s, R, rdata
    t = @elapsed begin
        rng = Xoshiro(seed)
        s = simulate_selection(n; scenario=sc, r2=r2, iv=IV, diagnostic=DIAGNOSTIC, rng=rng)
        raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
        priors_ = setup_default_priors(raw; sd_intercept_d=sdd)
        R = priors_.prior_theta.prior_Sigma.R
        rdata = auto_sigma_scale(raw).r
        for ch in 1:chains
            p = CM.InputParams(M=M, thin=max(1, M ÷ ndraws), scale_data=(true, true), verbose=false, model="marginal",
                               slopes=:common, hierarchical=true, sigma_scale=:hier,
                               collapsed_move=move, collapsed_steps=1, collapsed_adapt=1000, burnin_hold=0)   # pinned (stage 6 :auto)
            crng = Xoshiro(seed + 1000ch)
            st, input, out = CM.dpm!(CM.dpm_init(raw, priors_, p; rng=crng)...; rng=crng)
            b = length(out.out_dp) ÷ 4
            push!(effs, CM.effects(out, input; rng=crng, burn=b, n_g0=n_g0))
            sp = out.out_sep[(b + 1):end]
            append!(seps, sp); push!(chsep, mean(sp))
            append!(ks, [count(>(0), dp.njs) for dp in out.out_dp[(b + 1):end]])
            append!(k5s, [count(>=(0.05n), dp.njs) for dp in out.out_dp[(b + 1):end]])
            append!(rp, out.out_r[(b + 1):end])
            if move != :none
                a = collapsed_acceptance(st)
                push!(acc, a.rate); push!(lam, a.lambda)
            end
        end
        e = CM.effects_summary(effs)
    end
    f4(v) = isempty(v) ? "NaN" : @sprintf("%.4f", mean(v))
    rows = String[]
    for (est, ptruth, struth) in ((:pate, s.truth.population.pate, s.truth.sample.ate),
                                  (:patt, s.truth.population.patt, s.truth.sample.att),
                                  (:patu, s.truth.population.patu, s.truth.sample.atu))
        v = getfield(e, est)
        lo, hi = v.q[1], v.q[3]
        cm = join([@sprintf("%.6f", mean(getfield(x, est))) for x in effs], ";")
        push!(rows, join(Any[sc, n, r2, IV, "hier", DIAGNOSTIC, rep, seed, est,
                             @sprintf("%.6f", v.mean), @sprintf("%.6f", lo), @sprintf("%.6f", hi), @sprintf("%.6f", hi - lo),
                             @sprintf("%.6f", ptruth), @sprintf("%.6f", struth), Int(lo < ptruth < hi), Int(lo < struth < hi),
                             @sprintf("%.6f", v.mean - ptruth), @sprintf("%.6f", v.mean - struth),
                             @sprintf("%.4f", v.rhat), @sprintf("%.1f", v.ess_bulk), @sprintf("%.4f", mean(seps)),
                             @sprintf("%.3f", mean(ks)), @sprintf("%.4f", R[2, 2]), @sprintf("%.4f", R[3, 3]),
                             @sprintf("%.1f", s.info.first_stage_F), @sprintf("%.1f", t),
                             @sprintf("%.3f", mean(k5s)),
                             isempty(rp) ? "NaN" : @sprintf("%.4f", mean(x[1] for x in rp)),
                             isempty(rp) ? "NaN" : @sprintf("%.4f", mean(x[2] for x in rp)),
                             @sprintf("%.4f", rdata[1]), @sprintf("%.4f", rdata[2]),
                             arm, sdd, move, cm, join([@sprintf("%.4f", x) for x in chsep], ";"), f4(acc), f4(lam)], ","))
    end
    open(io -> print(io, join(rows, "\n") * "\n"), outfile, "a")   # one write per task
    @printf("done %s rep %d arm %s (%.0f s): PATE R-hat %.3f, PATU R-hat %.3f\n", ck, rep, arm, t, e.pate.rhat, e.patu.rhat)
    flush(stdout)
end

for (ci, rep, arm) in tasks
    try
        run_task(ci, rep, arm)
    catch err
        println("FAILED $(cellkey(CELLS[ci][1:3]...)) rep $rep arm $arm: ", sprint(showerror, err))
        flush(stdout)
    end
end
println("phase6d: finished")

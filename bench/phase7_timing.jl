# bench/phase7_timing.jl -- Phase 7 stage 6, check B1 (docs/briefs/phase7_flip_brief.md, part B1 and
# its adopted plan critique, which supersedes): the time cost of the burn-in hold, arm D
# (burnin_hold = 0) against arm F (burnin_hold = 500). Informational; written before the run.
#
#   OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase7_timing.jl
#   keys: out=bench/phase7_timing.csv  cells=5,2 (indices into bench/phase7_confirm.jl's CELLS:
#         5 = mixture n = 2000 r2 = 0.95, 2 = mixture n = 500 r2 = 0.95)  reps=1-3 (a range a-b or a
#         comma list)  M=6000 (sweeps per chain)  M1=500 (sweeps of the first dpm! call)  draws=2000
#         (thin = M / draws = 3)  hold=500 (arm F)  vn=200 (n of the equivalence check)
#         check_only=1 (stop after the equivalence check; nothing written)
#   Smoke: e.g. M=300 M1=60 draws=100 hold=40 reps=1 out=<scratch>.csv
# One process, one thread, nothing else running. The settings are 6d's, through
# bench/phase7_confirm.jl's own arm_params, cellkey and repseed (included as a library), so a run
# here is chain 1 of that rep under arm D or F exactly: data from Xoshiro(seed), crng =
# Xoshiro(seed + 1000).
#
# Per rep the arms run in ABBA order, D, F, F, D (each arm twice; the repeats measure only machine
# noise, so the effective sample is the 3 reps per cell). Per run, on one crng:
#   1. dpm_init (timed: t_init), with params.M = M1;
#   2. burnin_fit on a deepcopy of the fresh post-dpm_init state and input and a copy of crng
#      (timed: t_fit; in every run, D included, since the fit does not depend on the arm; the
#      copies leave the chain untouched);
#   3. dpm! with M = M1 (timed: t_a; sweeps 1..M1; under F this call also computes the fit, in situ,
#      from the same state and rng as the copy in 2);
#   4. dpm! with M = M - M1 continuing the same state, output and crng (timed: t_b; sweeps M1+1..M).
# GC.gc() before each timed call. 2-4 continue one chain: two dpm! calls on one rng are one M-sweep
# chain (the sweep number, which keys the hold and the move's adaptation, counts over calls, and
# saving draws takes no random numbers). Saved draws are per call (every thin-th sweep of the call),
# so with M1 % thin != 0 the second call's draws sit at other sweeps than a single call's (here 503,
# 506, ... instead of 501, 504, ...); the chain itself is the same. A check before the timed runs
# (small data, n = vn, the run's M, M1 and hold, both arms) verifies this bit for bit: at the run's
# thin, the first M1 ÷ thin draws match a single M-sweep call and so do the final state and rng; at
# thin = 1, every saved draw matches. The run stops if it fails.
# A compile run (both arms, burnin_fit and the continuation, small data, own RNG) comes first.
#
# Output: <out>, one row per run (cell, rep, slot 1-4, arm), written as each run ends. Per-sweep
# times: sweep_a = t_a / M1 under D and (t_a - t_fit) / M1 under F (the fit taken out with the
# separately timed copy); sweep_b = t_b / (M - M1). chain = t_a + t_b (fit + sweeps 1..M1 + sweeps
# M1+1..M: the brief's whole-chain time). J_a, J_b: mean number of occupied clusters over the saved
# draws of each call. Summary: bench/phase7_timing_summary.jl.
using LinearAlgebra
const PHASE7_CONFIRM_LIB = true
include("phase7_confirm.jl")   # CELLS, cellkey, repseed, arm_params, ARMS (HOLD from hold=), IV, ...

touts = get(ARGD, "out", "bench/phase7_timing.csv")
tcells = parse.(Int, split(get(ARGD, "cells", "5,2"), ","))
function parsereps(s)
    occursin("-", s) && return (:)(parse.(Int, split(s, "-"))...)
    return parse.(Int, split(s, ","))
end
treps = collect(parsereps(get(ARGD, "reps", "1-3")))
const MT = M                                    # confirm's M= key: sweeps per chain
const M1 = parse(Int, get(ARGD, "M1", "500"))
const VN = parse(Int, get(ARGD, "vn", "200"))
0 < M1 < MT || error("need 0 < M1 < M")
isfile(touts) && error("$touts exists; remove it or pass out=")

## bit-for-bit equality of two values (Float64 by ===, so -0.0 and NaN payloads count)
bitsame(a::Number, b::Number) = typeof(a) == typeof(b) && a === b
bitsame(a::AbstractArray, b::AbstractArray) = typeof(a) == typeof(b) && size(a) == size(b) && all(i -> bitsame(a[i], b[i]), eachindex(a, b))
function bitsame(a, b)
    typeof(a) == typeof(b) || return false
    fn = fieldnames(typeof(a))
    isempty(fn) && return a === b
    for f in fn
        isdefined(a, f) == isdefined(b, f) || return false
        isdefined(a, f) || continue
        bitsame(getfield(a, f), getfield(b, f)) || return false
    end
    return true
end
## the saved per-draw fields of an output, draws idx
drawfields(out, idx) = (out.out_dp[idx], out.out_theta[idx], out.out_hyper[idx], out.out_sep[idx], out.out_r[idx])

## the data of (cell, rep), as bench/phase7_confirm.jl's run_task makes them (n = the cell's, or ncell)
function tdata(ci, rep; ncell::Integer=CELLS[ci][2])
    sc, _, r2, _ = CELLS[ci]
    seed = repseed(cellkey(sc, CELLS[ci][2], r2), rep)
    s = simulate_selection(ncell; scenario=sc, r2=r2, iv=IV, diagnostic=DIAGNOSTIC, rng=Xoshiro(seed))
    raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
    return raw, setup_default_priors(raw; sd_intercept_d=SDD), seed
end

nJ(out, idx) = mean(count(>(0), dp.njs) for dp in out.out_dp[idx])

## one timed run: chain 1 of (raw, seed) under arm, split M1 + (Mt - M1)
function timed_run(raw, priors_, seed, arm; Mt::Integer=MT, m1::Integer=M1)
    p = arm_params(arm, Mt, NDRAWS)
    p.M = m1
    crng = Xoshiro(seed + 1000)
    GC.gc()
    t_init = @elapsed (ini = CM.dpm_init(raw, priors_, p; rng=crng))
    st, input, out = ini
    fst, finput, frng = deepcopy(st), deepcopy(input), copy(crng)
    GC.gc()
    t_fit = @elapsed CM.burnin_fit(frng, fst, finput)
    GC.gc()
    t_a = @elapsed CM.dpm!(st, input, out; rng=crng)
    na = length(out.out_dp)
    input.params.M = Mt - m1
    GC.gc()
    t_b = @elapsed CM.dpm!(st, input, out; rng=crng)
    st.state_sampler.batch_m == Mt || error("chain ran $(st.state_sampler.batch_m) sweeps, expected $Mt")
    hold = ARMS[arm][1]
    sweep_a = (t_a - (hold > 0 ? t_fit : 0.0)) / m1
    return (; t_init, t_fit, t_a, t_b, sweep_a, sweep_b=t_b / (Mt - m1), chain=t_a + t_b, hold, thin=p.thin,
            ndraw=length(out.out_dp), J_a=nJ(out, 1:na), J_b=nJ(out, (na + 1):length(out.out_dp)))
end

## the equivalence check: M1 + (M - M1) sweeps in two dpm! calls = one M-sweep call, bit for bit
function split_vs_single(raw, priors_, seed, arm, thin_override)
    function chain(split::Bool)
        p = arm_params(arm, MT, NDRAWS)
        thin_override === nothing || (p.thin = thin_override)
        split && (p.M = M1)
        crng = Xoshiro(seed + 1000)
        st, input, out = CM.dpm!(CM.dpm_init(raw, priors_, p; rng=crng)...; rng=crng)
        if split
            input.params.M = MT - M1
            st, input, out = CM.dpm!(st, input, out; rng=crng)
        end
        return st, out, crng, p.thin
    end
    s1, o1, r1, t = chain(true)
    s2, o2, r2, _ = chain(false)
    nfirst = M1 ÷ t
    ok_first = bitsame(drawfields(o1, 1:nfirst), drawfields(o2, 1:nfirst))
    ok_all = length(o1.out_dp) == length(o2.out_dp) && bitsame(drawfields(o1, eachindex(o1.out_dp)), drawfields(o2, eachindex(o2.out_dp)))
    ok_state = bitsame(s1, s2)
    ok_rng = r1 == r2
    return (; thin=t, nfirst, ndraw=(length(o1.out_dp), length(o2.out_dp)), ok_first, ok_all, ok_state, ok_rng)
end

println("phase7_timing: cells $(tcells), reps $(treps), M = $MT (M1 = $M1), draws = $NDRAWS, hold (F) = $HOLD -> $touts")
println("threads: julia $(Threads.nthreads()), BLAS $(BLAS.get_num_threads()); ",
        "OPENBLAS_NUM_THREADS = $(get(ENV, "OPENBLAS_NUM_THREADS", "unset"))")
flush(stdout)

## compile run: both arms, the fit and the continuation, on small data with its own RNG seed
let t0 = time()
    with_logger(NullLogger()) do
        raw, pr, _ = tdata(tcells[1], 1; ncell=200)
        for arm in ("D", "F")
            timed_run(raw, pr, 1, arm; Mt=24, m1=12)
        end
    end
    @printf("compile run done (%.0f s)\n", time() - t0)
    flush(stdout)
end

## the equivalence check (small data, the run's M, M1, thin and hold)
let t0 = time(), bad = 0
    with_logger(NullLogger()) do
        raw, pr, seed = tdata(tcells[1], 1; ncell=VN)
        for arm in ("D", "F"), th in (nothing, 1)
            v = split_vs_single(raw, pr, seed, arm, th)
            ok = v.ok_first && v.ok_state && v.ok_rng && (th === nothing || v.ok_all)
            ok || (bad += 1)
            @printf("equivalence, arm %s, thin %d (n = %d, %d + %d sweeps vs %d): first %d draws %s; all %d/%d draws %s; final state %s; rng %s -> %s\n",
                    arm, v.thin, VN, M1, MT - M1, MT, v.nfirst, v.ok_first ? "equal" : "DIFFER", v.ndraw..., v.ok_all ? "equal" : "differ",
                    v.ok_state ? "equal" : "DIFFER", v.ok_rng ? "equal" : "DIFFER", ok ? "ok" : "FAIL")
        end
    end
    @printf("equivalence check done (%.0f s)\n", time() - t0)
    bad == 0 || (println("EQUIVALENCE CHECK FAILED: stopping"); exit(1))
    get(ARGD, "check_only", "0") == "1" && (println("check_only=1: stopping after the check"); exit(0))
    flush(stdout)
end

const THEADER = "cell,scenario,n,r2,rep,seed,slot,arm,hold,M,M1,thin,ndraw,t_init,t_fit,t_a,t_b,sweep_a,sweep_b,chain,J_a,J_b"
open(io -> println(io, THEADER), touts, "w")
g6(x) = @sprintf("%.6f", x)
for ci in tcells, rep in treps
    raw, pr, seed = tdata(ci, rep)
    sc, n, r2, _ = CELLS[ci]
    for (slot, arm) in enumerate(("D", "F", "F", "D"))
        r = with_logger(NullLogger()) do
            timed_run(raw, pr, seed, arm)
        end
        line = join(Any[ci, sc, n, r2, rep, seed, slot, arm, r.hold, MT, M1, r.thin, r.ndraw, g6(r.t_init), g6(r.t_fit), g6(r.t_a), g6(r.t_b),
                        @sprintf("%.8f", r.sweep_a), @sprintf("%.8f", r.sweep_b), g6(r.chain), @sprintf("%.3f", r.J_a), @sprintf("%.3f", r.J_b)], ",")
        open(io -> println(io, line), touts, "a")
        @printf("cell %d rep %d slot %d arm %s: init %.2f s, fit %.2f s, sweeps 1-%d %.2f s, %d-%d %.2f s (%.2f / %.2f ms per sweep), J %.2f / %.2f\n",
                ci, rep, slot, arm, r.t_init, r.t_fit, M1, r.t_a, M1 + 1, MT, r.t_b, 1000r.sweep_a, 1000r.sweep_b, r.J_a, r.J_b)
        flush(stdout)
    end
end
println("phase7_timing: finished")

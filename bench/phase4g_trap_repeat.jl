# bench/phase4g_trap_repeat.jl -- Phase 4g trap diagnostics, replicated (after the plan critique).
# Mixture n = 2000, r2 = 0.95, diagnostic, iv = 1, rep 1, chain 3 (the chain that traps under :outcome).
#   escape: from the trapped state (300 sweeps with :outcome, separated share ~0.26), 10 continuations
#           per arm (none / outcome / all) of 6000 sweeps; separated share every 100 sweeps.
#   entry:  from the pre-trap state (25 sweeps with :outcome), 10 continuations per arm of 2000
#           sweeps; separated share every 100 sweeps.
# Each move arm starts from a fresh proposal (CollapsedAdapt()) and adapts over the continuation's
# first 1000 sweeps, then freezes. Continuation seeds depend on (test, k), not on the arm.
#   OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase4g_trap_repeat.jl shard=i/K
# Output: bench/phase4g_trap_repeat.shard<i>.csv (test,arm,k,sweep,sep,kocc).
using CausalMixtures, Random, Statistics, Printf
const CM = CausalMixtures
const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
shard, nshard = parse.(Int, split(get(ARGD, "shard", "1/1"), "/"))
nrep = parse(Int, get(ARGD, "k", "10"))
n, r2, iv, diagnostic, seed0, rep, ch = 2000, 0.95, 1.0, true, 20261127, 1, 3
sc = :mixture
seed = Int(hash(("$sc|$n|$r2|$iv|$diagnostic", rep, seed0)) % typemax(Int32))
s = simulate_selection(n; scenario=sc, r2=r2, iv=iv, diagnostic=diagnostic, rng=Xoshiro(seed))
raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
pr = setup_default_priors(raw)
ip(M, arm, adapt) = CM.InputParams(M=M, scale_data=(true, true), verbose=false, model="marginal",
                                   collapsed_move=arm, collapsed_adapt=adapt, burnin_hold=0)

## the start states: the trapping chain after 25 (entry) and 300 (escape) sweeps with :outcome
crng = Xoshiro(seed + 1000ch)
st25, in1, _ = CM.dpm!(CM.dpm_init(raw, pr, ip(25, :outcome, 1000); rng=crng)...; rng=crng)
d = in1.data.d
st25c = deepcopy(st25)
st300, _, _ = CM.dpm!(st25, in1, CM.GibbsOut(0); rng=crng)   # in1 has M = 25: run 11 more chunks
for _ in 2:11
    global st300
    st300, _, _ = CM.dpm!(st300, in1, CM.GibbsOut(0); rng=crng)
end
st300 = deepcopy(st300)
@printf("start states: sweep %d sep %.3f | sweep %d sep %.3f\n", st25c.state_sampler.batch_m,
        CM.separated_share(st25c.state_dp, d), st300.state_sampler.batch_m, CM.separated_share(st300.state_dp, d))
flush(stdout)

jobs = [(test, arm, k) for test in ("escape", "entry") for k in 1:nrep for arm in (:none, :outcome, :all)]
myjobs = [j for (i, j) in enumerate(jobs) if (i - 1) % nshard == shard - 1]
outfile = nshard > 1 ? "bench/phase4g_trap_repeat.shard$(shard).csv" : "bench/phase4g_trap_repeat.csv"
open(io -> println(io, "test,arm,k,sweep,sep,kocc"), outfile, "w")
for (test, arm, k) in myjobs
    st = deepcopy(test == "escape" ? st300 : st25c)
    st.state_sampler.collapsed = CM.CollapsedAdapt()
    b0 = st.state_sampler.batch_m
    inp = CM.dpm_init(raw, pr, ip(100, arm, b0 + 1000); rng=Xoshiro(7))[2]   # the GibbsInput (data, priors, params)
    rng = Xoshiro(hash((test, k, 4242)))
    nchunk = test == "escape" ? 60 : 20
    rows = String[]
    t = @elapsed for c in 1:nchunk
        st, _, _ = CM.dpm!(st, inp, CM.GibbsOut(0); rng=rng)
        push!(rows, @sprintf("%s,%s,%d,%d,%.4f,%d", test, arm, k, 100c, CM.separated_share(st.state_dp, d),
                             count(>(0), st.state_dp.njs)))
    end
    open(io -> foreach(r -> println(io, r), rows), outfile, "a")
    @printf("done %s %s k %d (%.0f s): final sep %s\n", test, arm, k, t, split(rows[end], ",")[5])
    flush(stdout)
end
println("finished")

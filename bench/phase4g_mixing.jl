# bench/phase4g_mixing.jl -- Phase 4g stage 2 (A): does the collapsed move (option D) improve mixing
# and coverage in a coverage-style run? Common random numbers: per (scenario, rep) the data and the
# chain seeds do not depend on the arm, so arm differences are paired.
#
#   OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase4g_mixing.jl key=value ...
# keys: scenario=mixture,gaussian  n=2000  r2=0.95  iv=1  diagnostic=true  arms=none,outcome
#       reps=20  chains=4  M=6000  draws=2000  n_g0=5  seed=20261127  out=bench/phase4g_mixing.csv
#       shard=1/1  J=20 (initial clusters: setup_default_priors(raw; J))  repset= (comma list of reps;
#       default 1:reps)
# Model: marginal, :common, defaults (C3 via setup_default_priors(raw), hierarchical intercepts,
# sigma_scale = :hier, collapsed_adapt = 1000); arm = collapsed_move (:none or :outcome / :all).
# Burn-in: the first 25% of saved draws. One CSV row per (task, estimand) for PATE / PATT / PATU,
# with the move's post-adaptation acceptance and frozen lambda (means over chains) and seconds.
# Resumable: finished (scenario, rep, arm) triples in <out> or its shards (<base>.shard<i>.csv) are
# skipped.
using CausalMixtures, Random, Statistics, Printf
const CM = CausalMixtures

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
lst(k, d) = split(get(ARGD, k, d), ",")
scenarios = Symbol.(lst("scenario", "mixture,gaussian"))
n = parse(Int, get(ARGD, "n", "2000"))
r2 = parse(Float64, get(ARGD, "r2", "0.95"))
iv = parse(Float64, get(ARGD, "iv", "1"))
diagnostic = parse(Bool, get(ARGD, "diagnostic", "true"))
arms = Symbol.(lst("arms", "none,outcome"))
reps = parse(Int, get(ARGD, "reps", "20"))
repset = haskey(ARGD, "repset") ? parse.(Int, lst("repset", "")) : collect(1:reps)
J0 = parse(Int, get(ARGD, "J", "20"))
chains = parse(Int, get(ARGD, "chains", "4"))
M = parse(Int, get(ARGD, "M", "6000"))
ndraws = parse(Int, get(ARGD, "draws", "2000"))
n_g0 = parse(Int, get(ARGD, "n_g0", "5"))
seed0 = parse(Int, get(ARGD, "seed", "20261127"))
outfile = get(ARGD, "out", "bench/phase4g_mixing.csv")
shard, nshard = parse.(Int, split(get(ARGD, "shard", "1/1"), "/"))
base = replace(outfile, r"\.csv$" => "")
nshard > 1 && (outfile = "$(base).shard$(shard).csv")

const HEADER = "scenario,n,r2,iv,diagnostic,rep,arm,seed,estimand,mean,lo,hi,width,pop_truth,sample_truth," *
               "cover_pop,cover_sample,bias_pop,rhat,ess_bulk,ndraws,k_mean,sep_share,acc,acc_adapt,lambda,secs"

done = Set{Tuple{String,Int,String}}()
dir, bn = dirname(base), basename(base)
for f in readdir(isempty(dir) ? "." : dir; join=true)
    occursin(Regex("^" * bn * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
    for line in Iterators.drop(eachline(f), 1)
        fl = split(line, ",")
        length(fl) < 7 && continue
        push!(done, (String(fl[1]), parse(Int, fl[6]), String(fl[7])))
    end
end
isfile(outfile) || open(io -> println(io, HEADER), outfile, "w")
## rep-major order, arms adjacent, so a partial run still has paired tasks
alltasks = [(sc, rep, arm) for rep in repset for sc in scenarios for arm in arms]
tasks = [t for (k, t) in enumerate(alltasks) if (k - 1) % nshard == shard - 1 && !((String(t[1]), t[2], String(t[3])) in done)]
println("phase4g_mixing: $(length(alltasks)) tasks, $(length(tasks)) to run in shard $shard/$nshard -> $outfile (seed0 = $seed0)")
flush(stdout)

## the arm does not enter the seed: common random numbers
dataseed(sc, rep) = Int(hash(("$sc|$n|$r2|$iv|$diagnostic", rep, seed0)) % typemax(Int32))

function run_task(sc, rep, arm)
    seed = dataseed(sc, rep)
    s = simulate_selection(n; scenario=sc, r2=r2, iv=iv, diagnostic=diagnostic, rng=Xoshiro(seed))
    raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
    pr = setup_default_priors(raw; J=J0)
    effs, ks, seps, acc, acca, lam = CM.Effects[], Float64[], Float64[], Float64[], Float64[], Float64[]
    t = @elapsed for ch in 1:chains
        p = CM.InputParams(M=M, thin=max(1, M ÷ ndraws), scale_data=(true, true), verbose=false,
                           model="marginal", collapsed_move=arm, burnin_hold=0)
        crng = Xoshiro(seed + 1000ch)
        st, input, out = CM.dpm!(CM.dpm_init(raw, pr, p; rng=crng)...; rng=crng)
        b = length(out.out_dp) ÷ 4
        push!(effs, CM.effects(out, input; rng=crng, burn=b, n_g0=n_g0))
        append!(ks, [count(>(0), dp.njs) for dp in out.out_dp[(b + 1):end]])
        append!(seps, out.out_sep[(b + 1):end])
        if arm != :none
            a = collapsed_acceptance(st)
            push!(acc, a.rate); push!(acca, a.rate_adapt); push!(lam, a.lambda)
        end
    end
    e = CM.effects_summary(effs)
    nd = sum(length(x.pate) for x in effs)
    f4(v) = isempty(v) ? "NaN" : @sprintf("%.4f", mean(v))
    rows = String[]
    for (est, ptruth, struth) in ((:pate, s.truth.population.pate, s.truth.sample.ate),
                                  (:patt, s.truth.population.patt, s.truth.sample.att),
                                  (:patu, s.truth.population.patu, s.truth.sample.atu))
        v = getfield(e, est)
        lo, hi = v.q[1], v.q[3]
        push!(rows, join(Any[sc, n, r2, iv, diagnostic, rep, arm, seed, est,
                             @sprintf("%.6f", v.mean), @sprintf("%.6f", lo), @sprintf("%.6f", hi), @sprintf("%.6f", hi - lo),
                             @sprintf("%.6f", ptruth), @sprintf("%.6f", struth), Int(lo < ptruth < hi), Int(lo < struth < hi),
                             @sprintf("%.6f", v.mean - ptruth), @sprintf("%.4f", v.rhat), @sprintf("%.1f", v.ess_bulk), nd,
                             @sprintf("%.3f", mean(ks)), @sprintf("%.4f", mean(seps)), f4(acc), f4(acca), f4(lam),
                             @sprintf("%.1f", t)], ","))
    end
    open(io -> foreach(r -> println(io, r), rows), outfile, "a")
    @printf("done %s rep %d arm %s (%.0f s): PATE ESS %.0f, PATT ESS %.0f, PATU ESS %.0f, acc %s\n",
            sc, rep, arm, t, e.pate.ess_bulk, e.patt.ess_bulk, e.patu.ess_bulk, f4(acc))
    flush(stdout)
end

for (sc, rep, arm) in tasks
    try
        run_task(sc, rep, arm)
    catch err
        println("FAILED $sc rep $rep arm $arm: ", sprint(showerror, err))
        flush(stdout)
    end
end
println("phase4g_mixing: finished")

# bench/phase6e_z03.jl -- Phase 6e part A: the collapsed move on weak-instrument hedonic data,
# over many datasets (docs/briefs/phase6e_brief.md, as revised after the plan critique).
#
# Data: generate_hedonic_data(500, s; gamma = [-1.0, 1.0, 0.3]) (the z03 DGP), s = 1..S.
# Runs, per dataset: models marginal (slopes = :common, hierarchical = true, sigma_scale = :hier,
# setup_default_priors(raw)) and gaussian (setup_default_priors(raw; J = 1)), each with
# collapsed_move = :none, :outcome, :all (collapsed_steps = 1, collapsed_adapt = 1000); 4 chains x
# M = 6000, thin = M / draws, the first 25% of saved draws dropped, effects(...; n_g0 = 5).
# Seeds: per (s, c) one crng = Xoshiro(Int(hash((s, c, 20261203)) % typemax(Int32))), used by dpm_init,
# dpm! and effects in that order; the same in every (model, arm), so contrasts are paired.
# Task unit = one dataset; inside it, chains outer and the six (model, arm) runs inner, back to
# back (timings on the same core). One compile run per process first.
#
#   OPENBLAS_NUM_THREADS=1 julia --project=. -t 1 bench/phase6e_z03.jl shard=i/K
#   keys: S=20 (datasets 1..S; or sset=comma list)  M=6000 draws=2000 chains=4 n_g0=5
#         out=bench/phase6e_z03.csv  shard=1/1
#   Phase 6f keys (defaults = the z03 run above): dgp=hedonic (or sim: simulate_selection(n;
#   scenario = :gaussian) with its defaults, data rng Xoshiro(Int(hash((:sim, n, s, 20261204)) %
#   typemax(Int32))), sample truths)  gamma=-1,1,0.3 (hedonic only)  n=500  models=marginal,gaussian
# Output: <out> or <out>.shard<i>.csv, one row per (s, model, arm, estimand). Resumable: datasets
# with all 3 × (models × 3) rows in the run's files are skipped; a partial dataset is rerun (one write per task).
using CausalMixtures, Random, Statistics, Printf
const CM = CausalMixtures

const ARGD = Dict(split(a, "=")[1] => split(a, "=")[2] for a in ARGS)
S = parse(Int, get(ARGD, "S", "20"))
sset = haskey(ARGD, "sset") ? parse.(Int, split(ARGD["sset"], ",")) : collect(1:S)
M = parse(Int, get(ARGD, "M", "6000"))
ndraws = parse(Int, get(ARGD, "draws", "2000"))
chains = parse(Int, get(ARGD, "chains", "4"))
n_g0 = parse(Int, get(ARGD, "n_g0", "5"))
outfile = get(ARGD, "out", "bench/phase6e_z03.csv")
shard, nshard = parse.(Int, split(get(ARGD, "shard", "1/1"), "/"))
const SEED0 = 20261203
const DGP = get(ARGD, "dgp", "hedonic")
DGP in ("hedonic", "sim") || error("dgp must be hedonic or sim")
const N = parse(Int, get(ARGD, "n", "500"))
const GAMMA = parse.(Float64, split(get(ARGD, "gamma", "-1,1,0.3"), ","))
const MODELS = split(get(ARGD, "models", "marginal,gaussian"), ",")
all(in(("marginal", "gaussian")), MODELS) || error("models must be marginal and/or gaussian")
const RUNS = [(String(m), a) for m in MODELS for a in (:none, :outcome, :all)]
thin = max(1, M ÷ ndraws)

base = replace(outfile, r"\.csv$" => "")
nshard > 1 && (outfile = "$(base).shard$(shard).csv")
const HEADER = "s,model,arm,estimand,mean,sd,lo,hi,rhat,ess_bulk,ndraws,sample_truth,secs,acc,lambda,M,thin,seeds"

## finished datasets: all 18 rows present in this run's files
cnt = Dict{Int,Int}()
dir, bn = dirname(base), basename(base)
for f in readdir(isempty(dir) ? "." : dir; join=true)
    occursin(Regex("^" * bn * raw"(\.shard\d+)?\.csv$"), basename(f)) || continue
    for line in Iterators.drop(eachline(f), 1)
        fl = split(line, ",")
        length(fl) < 18 && continue
        s = parse(Int, fl[1]); cnt[s] = get(cnt, s, 0) + 1
    end
end
tasks = [s for (k, s) in enumerate(sset) if (k - 1) % nshard == shard - 1 && get(cnt, s, 0) < 3 * length(RUNS)]
isfile(outfile) || open(io -> println(io, HEADER), outfile, "w")
println("phase6e_z03: $(length(sset)) datasets, $(length(tasks)) to run in shard $shard/$nshard -> $outfile")
flush(stdout)

chainseed(s, c) = Int(hash((s, c, SEED0)) % typemax(Int32))
params(model, arm, MM) = CM.InputParams(M=MM, thin=MM == M ? thin : 1, scale_data=(true, true), verbose=false, model=model,
                                        slopes=:common, hierarchical=true, sigma_scale=:hier,
                                        collapsed_move=arm, collapsed_steps=1, collapsed_adapt=1000, burnin_hold=0)   # pinned (stage 6 :auto)

function setup(s)
    if DGP == "hedonic"
        data = generate_hedonic_data(N, s; gamma=GAMMA)
        raw = CM.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
        truth = (ate = data.true_effects.ate, tt = data.true_effects.tt, tut = data.true_effects.tut)
    else
        d = simulate_selection(N; scenario=:gaussian, rng=Xoshiro(Int(hash((:sim, N, s, 20261204)) % typemax(Int32))))
        raw = CM.RawData(d.formulas.formula_y, d.formulas.formula_d, d.df)
        truth = (ate = d.truth.sample.ate, tt = d.truth.sample.att, tut = d.truth.sample.atu)
    end
    pr = Dict("marginal" => setup_default_priors(raw), "gaussian" => setup_default_priors(raw; J=1))
    return truth, raw, pr
end

## compile run (every model and arm), so no task absorbs compilation
let (_, raw, pr) = setup(1)
    for (model, arm) in RUNS
        rng = Xoshiro(1)
        st, input, out = CM.dpm!(CM.dpm_init(raw, pr[model], params(model, arm, 30); rng=rng)...; rng=rng)
        CM.effects(out, input; rng=rng, burn=5, n_g0=n_g0)
    end
end

const CURRENT = Ref("")   # the (c, model, arm) being run, for FAILED lines

function run_dataset(s)
    te, raw, pr = setup(s)
    effs = Dict(r => CM.Effects[] for r in RUNS)
    secs = Dict(r => 0.0 for r in RUNS)
    acc = Dict(r => Float64[] for r in RUNS)
    lam = Dict(r => Float64[] for r in RUNS)
    for c in 1:chains, (model, arm) in RUNS
        CURRENT[] = "chain $c, $model/$arm"
        crng = Xoshiro(chainseed(s, c))
        t = @elapsed begin
            st, input, out = CM.dpm!(CM.dpm_init(raw, pr[model], params(model, arm, M); rng=crng)...; rng=crng)
        end
        secs[(model, arm)] += t
        b = length(out.out_dp) ÷ 4
        b * thin >= 1000 || error("burn-in of $(b * thin) sweeps is shorter than collapsed_adapt = 1000")
        push!(effs[(model, arm)], CM.effects(out, input; rng=crng, burn=b, n_g0=n_g0))
        if arm != :none
            a = collapsed_acceptance(st)
            push!(acc[(model, arm)], a.rate); push!(lam[(model, arm)], a.lambda)
        end
    end
    seeds = join([chainseed(s, c) for c in 1:chains], ";")
    f4(v) = isempty(v) ? "NaN" : @sprintf("%.4f", mean(v))
    rows = String[]
    for (model, arm) in RUNS
        e = CM.effects_summary(effs[(model, arm)])
        nd = sum(length(x.pate) for x in effs[(model, arm)])
        for (est, tr) in ((:pate, te.ate), (:patt, te.tt), (:patu, te.tut))
            v = getfield(e, est)
            push!(rows, join(Any[s, model, arm, est, @sprintf("%.6f", v.mean), @sprintf("%.6f", v.sd),
                                 @sprintf("%.6f", v.q[1]), @sprintf("%.6f", v.q[3]), @sprintf("%.4f", v.rhat),
                                 @sprintf("%.1f", v.ess_bulk), nd, @sprintf("%.6f", tr), @sprintf("%.2f", secs[(model, arm)]),
                                 f4(acc[(model, arm)]), f4(lam[(model, arm)]), M, thin, seeds], ","))
        end
    end
    open(io -> print(io, join(rows, "\n") * "\n"), outfile, "a")   # one write per task
    @printf("done s = %d: %s\n", s, join([@sprintf("%s/%s %.0fs", m, a, secs[(m, a)]) for (m, a) in RUNS], ", "))
    flush(stdout)
end

for s in tasks
    try
        run_dataset(s)
    catch err
        err isa InterruptException && rethrow()
        println("FAILED s = $s ($(CURRENT[])): ", sprint(showerror, err))
        flush(stdout)
    end
end
println("phase6e_z03: finished")

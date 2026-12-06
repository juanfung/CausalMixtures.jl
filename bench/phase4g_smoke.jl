# bench/phase4g_smoke.jl -- Phase 4g stage 1: a short mixing and timing smoke test of the
# collapsed move (option D). Not the mixing study (stage 2).
#   julia --project=. bench/phase4g_smoke.jl [chains] [M] [draws] [dgp]   (default 4 6000 2000 base)
# Data generate_hedonic_data(500, 1234) (dgp = base) or its weak-instrument variant (dgp = z03:
# gamma = [-1.0, 1.0, 0.3], as in bench/phase4f_mixing.jl); marginal :common with the defaults (C3 via
# setup_default_priors(raw), R2, hierarchical intercepts, sigma_scale = :hier, collapsed_adapt =
# 1000); collapsed_move = :none, :outcome, :all with the same seeds (20261127 + c). Each chain saves
# `draws` draws (thin = M / draws); the first 25% are burn-in. Reports, per move: ESS per 1000 draws
# (bulk) and R-hat of PATE, PATT, PATU (effects(), n_g0 = 5); the post-adaptation acceptance rate,
# the frozen lambda and the number of Hessians averaged into C^-1 (per chain); seconds per 1000
# sweeps (the median over chains, after a compile run). Writes markdown to stdout.
using CausalMixtures, Random, Statistics, Printf, LinearAlgebra
const CM = CausalMixtures

chains = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 4
M = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 6000
ndraw = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 2000
dgp = length(ARGS) > 3 ? ARGS[4] : "base"
const SEED = 20261127
thin = M ÷ ndraw
burn = ndraw ÷ 4

data = dgp == "base" ? generate_hedonic_data(500, 1234) :
       dgp == "z03" ? generate_hedonic_data(500, 1234; gamma=[-1.0, 1.0, 0.3]) : error("unknown dgp $dgp")
raw = CM.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
pr = setup_default_priors(raw)
te = data.true_effects
println("# Phase 4g smoke test: collapsed move off / :outcome / :all\n")
println("generate_hedonic_data(500, 1234), dgp = $dgp (sample ATE $(round(te.ate, digits=3))), marginal :common defaults, ",
        "$chains chains x $M sweeps, $ndraw draws saved per chain (thin $thin), first $burn discarded; ",
        "effects(n_g0 = 5); julia $(VERSION), $(Threads.nthreads()) thread(s).\n")

params(mv; MM=M) = CM.InputParams(M=MM, thin = MM == M ? thin : 1, scale_data=(true, true), verbose=false,
                                  model="marginal", collapsed_move=mv, burnin_hold=0)
rows = []
for mv in (:none, :outcome, :all)
    ## compile run
    let rng = Xoshiro(1)
        CM.dpm!(CM.dpm_init(raw, pr, params(mv; MM=20); rng=rng)...; rng=rng)
    end
    tr = Dict(k => Vector{Vector{Float64}}() for k in ("PATE", "PATT", "PATU", "k"))
    secs, acc, lam, nh, racc = Float64[], Float64[], Float64[], Int[], Float64[]
    for c in 1:chains
        rng = Xoshiro(SEED + c)
        st, input, out = CM.dpm_init(raw, pr, params(mv); rng=rng)
        t = @elapsed (st, input, out) = CM.dpm!(st, input, out; rng=rng)
        push!(secs, 1000 * t / M)
        e = effects(out, input; rng=Xoshiro(SEED + 100 + c), n_g0=5, burn=burn)
        push!(tr["PATE"], e.pate); push!(tr["PATT"], e.patt); push!(tr["PATU"], e.patu)
        push!(tr["k"], Float64.(trace_k(out)[(burn + 1):end]))
        if mv != :none
            a = collapsed_acceptance(st)
            push!(acc, a.rate); push!(lam, a.lambda); push!(nh, a.nhess); push!(racc, a.rate_adapt)
        end
    end
    nd = chains * (ndraw - burn)
    push!(rows, (mv=mv, tr=tr, nd=nd, secs=secs, acc=acc, lam=lam, nh=nh, racc=racc))
    flush(stdout)
end

println("## Effects: ESS per 1000 draws (bulk) and R-hat\n")
println("| collapsed_move | PATE mean (sd) | PATE ESS/1000 | PATE R-hat | PATT mean (sd) | PATT ESS/1000 | PATT R-hat | PATU mean (sd) | PATU ESS/1000 | PATU R-hat | k (R-hat) |")
println("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows
    cells = String[]
    for k in ("PATE", "PATT", "PATU")
        x = reduce(vcat, r.tr[k])
        push!(cells, @sprintf("%.3f (%.3f)", mean(x), std(x)), @sprintf("%.1f", 1000 * ess_bulk(r.tr[k]) / r.nd),
              @sprintf("%.3f", rhat(r.tr[k])))
    end
    kk = reduce(vcat, r.tr["k"])
    println("| :", r.mv, " | ", join(cells, " | "), " | ", @sprintf("%.2f (%.3f)", mean(kk), rhat(r.tr["k"])), " |")
end
println("\nSample truth: ATE $(round(te.ate, digits=3)), TT $(round(te.tt, digits=3)), TUT $(round(te.tut, digits=3)).\n")

println("## The collapsed move's proposal and acceptance, per chain\n")
println("| collapsed_move | acceptance after adaptation | acceptance during adaptation | frozen lambda | Hessians in C^-1 |")
println("|---|---|---|---|---|")
for r in rows
    r.mv == :none && continue
    f(v) = join([@sprintf("%.3f", x) for x in v], ", ")
    println("| :", r.mv, " | ", f(r.acc), " | ", f(r.racc), " | ", f(r.lam), " | ", join(r.nh, ", "), " |")
end

println("\n## Timing: seconds per 1000 sweeps (median over chains; per chain)\n")
println("| collapsed_move | s / 1000 sweeps | per chain |")
println("|---|---|---|")
for r in rows
    println("| :", r.mv, " | ", @sprintf("%.2f", median(r.secs)), " | ", join([@sprintf("%.2f", x) for x in r.secs], ", "), " |")
end

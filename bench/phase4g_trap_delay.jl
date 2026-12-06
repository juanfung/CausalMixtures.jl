# bench/phase4g_trap_delay.jl -- Phase 4g stage 2 diagnosis: a delayed move (1000 sweeps off, then 5000 with
# :outcome, adapting over sweeps 1001-2000), same data and chain seeds as bench/phase4g_mixing.jl.
#   julia --project=. bench/phase4g_trap_delay.jl 1,2,6,8     Output: bench/phase4g_trap_delay_output.txt.
## delayed move: 1000 sweeps with the move off, then 5000 with :outcome (adapting over sweeps 1001-2000)
using CausalMixtures, Random, Statistics, Printf
const CM = CausalMixtures
n, r2, iv, diagnostic, seed0 = 2000, 0.95, 1.0, true, 20261127
sc = :mixture
for rep in parse.(Int, split(ARGS[1], ","))
    seed = Int(hash(("$sc|$n|$r2|$iv|$diagnostic", rep, seed0)) % typemax(Int32))
    s = simulate_selection(n; scenario=sc, r2=r2, iv=iv, diagnostic=diagnostic, rng=Xoshiro(seed))
    raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
    pr = setup_default_priors(raw)
    pates, seps1, seps2 = Float64[], Float64[], Float64[]
    for ch in 1:4
        crng = Xoshiro(seed + 1000ch)
        p0 = CM.InputParams(M=1000, thin=1, scale_data=(true, true), verbose=false, model="marginal", collapsed_move=:none, burnin_hold=0)
        st, _, out0 = CM.dpm!(CM.dpm_init(raw, pr, p0; rng=crng)...; rng=crng)
        p1 = CM.InputParams(M=5000, thin=2, scale_data=(true, true), verbose=false, model="marginal", collapsed_move=:outcome,
                            collapsed_adapt=2000, burnin_hold=0)
        _, in1, _ = CM.dpm_init(raw, pr, p1; rng=Xoshiro(1))
        st, in1, out1 = CM.dpm!(st, in1, CM.GibbsOut(0); rng=crng)
        e = CM.effects(out1, in1; rng=crng, burn=500, n_g0=5)
        a = collapsed_acceptance(st)
        push!(pates, mean(e.pate)); push!(seps1, maximum(out0.out_sep[500:end])); push!(seps2, maximum(out1.out_sep[501:end]))
        @printf("rep %d ch %d: max sep (off, sweeps 500-1000) %.3f | max sep (on, post-burn) %.3f mean %.3f | PATE %.3f (truth %.3f) | acc %.3f lam %.2f nhess %d\n",
                rep, ch, seps1[end], seps2[end], mean(out1.out_sep[501:end]), pates[end], s.truth.population.pate, a.rate, a.lambda, a.nhess)
        flush(stdout)
    end
end

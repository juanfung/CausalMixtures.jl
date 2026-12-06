# bench/phase4g_trap_trace.jl -- Phase 4g stage 2 diagnosis: mixture n = 2000, r2 = 0.95, rep 1, chain 3 with
# collapsed_move = :outcome (the chain stuck in a separated cluster): the big clusters every 100 sweeps and
# around the first sweep with separated share > 0.2. Its part (2) (continuation) is superseded by
# phase4g_trap_escape.jl (it reused a pre-sized GibbsOut, so its out_sep line is not valid).
# Output: bench/phase4g_trap_trace_output.txt.
using CausalMixtures, Random, Statistics, Printf
const CM = CausalMixtures
n, r2, iv, diagnostic, seed0, rep = 2000, 0.95, 1.0, true, 20261127, 1
sc = :mixture
seed = Int(hash(("$sc|$n|$r2|$iv|$diagnostic", rep, seed0)) % typemax(Int32))
s = simulate_selection(n; scenario=sc, r2=r2, iv=iv, diagnostic=diagnostic, rng=Xoshiro(seed))
raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
pr = setup_default_priors(raw)
ch = 3
## (1) the on-chain, saving every sweep, latent labels every sweep for the first 1500
p = CM.InputParams(M=1500, thin=1, latent_thin=1, scale_data=(true, true), verbose=false, model="marginal", collapsed_move=:outcome, burnin_hold=0)
crng = Xoshiro(seed + 1000ch)
st, input, out = CM.dpm!(CM.dpm_init(raw, pr, p; rng=crng)...; rng=crng)
kz, kx = input.dims.kz, input.dims.kx
d = input.data.d
first_sep = findfirst(>(0.2), out.out_sep)
println("first sweep with sep > 0.2: ", first_sep)
lo = something(first_sep, 1500)
for m in vcat(1:100:1500, max(1, lo - 40):2:min(1500, lo + 20)) |> unique |> sort
    labs = out.out_labels[m]; th = out.out_theta[m]
    js = unique(labs)
    big = [j for j in js if count(==(j), labs) >= 100]
    str = join([@sprintf("[n %d tr %.2f a_d %.2f a_1 %.2f a_0 %.2f s12 %.2f]", count(==(j), labs), mean(d[labs .== j]),
                th[j].beta[1], th[j].beta[kz+1], th[j].beta[kz+kx+1], th[j].Sigma[1,2]) for j in big], " ")
    @printf("sweep %4d sep %.3f tau2 %s m %s | %s\n", m, out.out_sep[m], "", "", str)
end
flush(stdout)
## (2) continue the separated state with the move OFF for 3000 sweeps
p0 = CM.InputParams(M=3000, thin=1, scale_data=(true, true), verbose=false, model="marginal", collapsed_move=:none, burnin_hold=0)
_, in0, out0 = CM.dpm_init(raw, pr, p0; rng=Xoshiro(7))
st2, _, out0 = CM.dpm!(st, in0, out0; rng=Xoshiro(8))
println("move OFF from the end state: sep by 500-sweep block ", join([@sprintf("%.3f", mean(out0.out_sep[i:i+499])) for i in 1:500:2501], " "))

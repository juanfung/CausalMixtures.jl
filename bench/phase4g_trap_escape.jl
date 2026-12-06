# bench/phase4g_trap_escape.jl -- Phase 4g stage 2 diagnosis: from the trapped state of rep 1 chain 3 (300
# sweeps with :outcome), continue with the move off and, in parallel, on; separated share every 300 sweeps.
# Output: bench/phase4g_trap_escape_output.txt.
using CausalMixtures, Random, Statistics, Printf
const CM = CausalMixtures
n, r2, iv, diagnostic, seed0, rep = 2000, 0.95, 1.0, true, 20261127, 1
sc = :mixture
seed = Int(hash(("$sc|$n|$r2|$iv|$diagnostic", rep, seed0)) % typemax(Int32))
s = simulate_selection(n; scenario=sc, r2=r2, iv=iv, diagnostic=diagnostic, rng=Xoshiro(seed))
raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
pr = setup_default_priors(raw)
ch = 3
p = CM.InputParams(M=300, scale_data=(true, true), verbose=false, model="marginal", collapsed_move=:outcome, burnin_hold=0)
crng = Xoshiro(seed + 1000ch)
st, input, out = CM.dpm!(CM.dpm_init(raw, pr, p; rng=crng)...; rng=crng)
d = input.data.d
println("after 300 sweeps with the move: sep ", CM.separated_share(st.state_dp, d))
## continue with the move OFF, in chunks
_, in0, _ = CM.dpm_init(raw, pr, CM.InputParams(M=300, scale_data=(true, true), verbose=false, model="marginal", collapsed_move=:none, burnin_hold=0); rng=Xoshiro(7))
## and, from the same state, with the move ON (post-adaptation sweeps)
st_on = deepcopy(st)
r0, r1 = Xoshiro(8), Xoshiro(9)
for c in 1:20
    global st, st_on
    st, _, _ = CM.dpm!(st, in0, CM.GibbsOut(0); rng=r0)
    st_on, _, _ = CM.dpm!(st_on, input, CM.GibbsOut(0); rng=r1)
    @printf("off +%5d sweeps: sep %.3f k %d | on: sep %.3f k %d\n", 300c, CM.separated_share(st.state_dp, d), count(>(0), st.state_dp.njs),
            CM.separated_share(st_on.state_dp, d), count(>(0), st_on.state_dp.njs))
    flush(stdout)
end

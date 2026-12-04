# bench/geweke.jl -- long Geweke runs (Phase 4a exit check (a)); writes markdown tables to stdout.
#   julia --project=. bench/geweke.jl [M_sc] [M_mc]
# CM_RIDGE=1 runs the marginal and gaussian samplers with the ridge block (off by default);
# CM_HIERR=1 with the learned Sigma scale (sigma_scale = :hier).
# CM_COLLAPSED=outcome|all runs them with the collapsed move (Phase 4g; fixed proposal), which adds
# the intercept x sigma_1k and latent-data statistics. CM_CONFIGS selects the runs, as a comma list
# of model:slopes[:collapsed] (the third field overrides CM_COLLAPSED for that run), e.g.
#   CM_HIERR=1 CM_CONFIGS=marginal:common:outcome,gaussian:cluster:outcome julia --project=. bench/geweke.jl
# CM_ROTATION=move_first starts each marginal and gaussian sweep at the collapsed move (default
# latent_first); CM_COLLAPSED_STEPS sets collapsed_steps (default 1). CM_SEED sets the seed (default 1). CM_LATENT=1 adds the latent-data statistics without the move.
# CM_HIER=0 runs the marginal sampler with hierarchical = false (default 1); CM_R3=1 turns on R3
# (sigma23_step) in the marginal and gaussian samplers (Phase 6e).
# The harness runs each sweep latent steps first (test/GewekeHarness.jl, sweep!).
include(joinpath(@__DIR__, "..", "test", "GewekeHarness.jl"))
using .GewekeHarness, Printf
M_sc = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 500_000
M_mc = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 500_000
GewekeHarness.RIDGE[] = get(ENV, "CM_RIDGE", "0") == "1"
GewekeHarness.HIERR[] = get(ENV, "CM_HIERR", "0") == "1"   # learned Sigma scale (Phase 6a')
GewekeHarness.HIER[] = get(ENV, "CM_HIER", "1") == "1"     # hierarchical intercepts (marginal)
GewekeHarness.R3[] = get(ENV, "CM_R3", "0") == "1"         # sigma23_step
GewekeHarness.ROTATION[] = Symbol(get(ENV, "CM_ROTATION", "latent_first"))   # or move_first (Phase 4g)
GewekeHarness.CSTEPS[] = parse(Int, get(ENV, "CM_COLLAPSED_STEPS", "1"))   # collapsed_steps
const COLL0 = Symbol(get(ENV, "CM_COLLAPSED", "none"))     # collapsed move (Phase 4g)
GewekeHarness.LATENT[] = get(ENV, "CM_LATENT", "0") == "1"   # latent-data statistics without the move
seed = parse(Int, get(ENV, "CM_SEED", "1"))
configs = if haskey(ENV, "CM_CONFIGS")
    map(split(ENV["CM_CONFIGS"], ",")) do c
        f = split(c, ":")
        (String(f[1]), Symbol(f[2]), length(f) > 2 ? Symbol(f[3]) : COLL0)
    end
else
    [(m, s, COLL0) for (m, s) in (("marginal", :common), ("marginal", :cluster), ("gaussian", :cluster), ("blocked", :cluster))]
end
println("Geweke runs: n = 20 (generate_hedonic_data(20, $seed) covariates, standardized), C3 priors, ",
        "M_sc = $M_sc sweeps, M_mc = $M_mc forward draws, ridge_block = $(GewekeHarness.RIDGE[]), hierarchical = $(GewekeHarness.HIER[]), sigma23_step = $(GewekeHarness.R3[]), sigma_scale = $(GewekeHarness.HIERR[] ? ":hier" : ":fixed"), ",
        "seed = $seed, latent steps first in each sweep, julia ", VERSION, "\n")
for (m, s, cm) in configs
    GewekeHarness.COLLAPSED[] = cm
    r = geweke_run(m, s; M_sc=M_sc, M_mc=M_mc, seed=seed)
    @printf("### %s, slopes = %s%s: max |z| = %.2f (%d statistics; %.0f s of sweeps)\n\n", m, s,
            cm == :none || m == "blocked" ? "" : ", collapsed_move = :$cm", r.maxz, length(r.rows), r.secs)
    geweke_table(stdout, r)
    println()
    flush(stdout)
end

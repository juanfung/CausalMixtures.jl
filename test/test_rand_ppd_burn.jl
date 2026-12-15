# test/test_rand_ppd_burn.jl -- rand_ppd(...; burn) (docs/briefs/code_fixes_brief.md, section 3)
using Test, CausalMixtures, Random
isdefined(Main, :TestHelpers) || include("TestHelpers.jl")
using .TestHelpers
const CMP = CausalMixtures

const RP_DATA = generate_hedonic_data(120, 9)
const RP_RAW = CMP.RawData(RP_DATA.formulas.formula_y, RP_DATA.formulas.formula_d, RP_DATA.df)
const RP_PR = setup_default_priors(RP_RAW; J=3)

rp_quiet(f) = Test.collect_test_logs(f; min_level=Base.CoreLogging.Warn)[2]
rp_warns(f) = [string(l.message) for l in first(Test.collect_test_logs(f; min_level=Base.CoreLogging.Warn))]

## a 12-sweep chain with every setting explicit; the move and the hold only where they exist
function rp_chain(model; thin=1)
    hm = model in ("marginal", "gaussian")
    p = CMP.InputParams(; M=12, scale_data=(true, true), verbose=false, model=model, thin=thin, latent_thin=0,
                        sigma_scale=hm ? :hier : :fixed, collapsed_move=hm ? :all : :none, collapsed_adapt=4,
                        burnin_hold=model == "marginal" ? 3 : 0)
    pr = model == "fmn" ? setup_default_priors(RP_RAW; J=3, alpha_shape=0) : RP_PR
    rng = Xoshiro(41)
    st, input, out = rp_quiet(() -> CMP.dpm_init(RP_RAW, pr, p; rng=rng))
    st, input, out = rp_quiet(() -> CMP.dpm!(st, input, out; rng=rng))
    return input, out
end

## the sub-output of draws b+1:S built by hand, as bench/phase3_equivalence.jl does, plus
## out_hyper and out_r
function rp_sub(out, b)
    S = length(out.out_dp)
    sub = CMP.GibbsOut(S - b)
    for (r, m) in enumerate((b + 1):S)
        sub.out_dp[r] = out.out_dp[m]; sub.out_theta[r] = out.out_theta[m]
        sub.out_hyper[r] = out.out_hyper[m]; sub.out_r[r] = out.out_r[m]
    end
    return sub
end

## the model's draw function called directly: rand_ppd's body before burn was added
function rp_direct(rng, out, input, h)
    m = input.params.model
    m == "dpm" && return CMP.rand_dpm(rng, out, input.priors.prior_theta, h)
    m == "marginal" && return CMP.rand_marginal(rng, out, input, h)
    m == "blocked" && return CMP.rand_blocked(rng, out, h)
    m == "fmn" && return CMP.rand_fmn(rng, out, input, h)
    return CMP.rand_gaussian(rng, out, h)
end

@testset "rand_ppd burn: $model" for model in ("dpm", "marginal", "gaussian", "blocked", "fmn")
    input, out = rp_chain(model)
    S = length(out.out_dp)
    xb, wb = mean_covariates(input)
    h = ppd_design(input, xb, wb)
    ## burn = 0: the old draws, same RNG calls
    y0 = rp_quiet(() -> rand_ppd(Xoshiro(5), out, input, xb, wb))
    @test y0 == rp_direct(Xoshiro(5), out, input, h)
    @test y0 == rp_quiet(() -> rand_ppd(Xoshiro(5), out, input, xb, wb; burn=0))
    ## burn = b: S - b columns, the old rand_ppd on a hand-built sub-output of draws b+1:S
    for b in (1, 5, S - 1)
        y = rp_quiet(() -> rand_ppd(Xoshiro(6), out, input, xb, wb; burn=b))
        @test size(y) == (3, S - b)
        @test y == rp_direct(Xoshiro(6), rp_sub(out, b), input, h)
    end
    ## keywords pass through the global-RNG and znew methods
    Random.seed!(8); yg = rp_quiet(() -> rand_ppd(out, input, xb, wb; burn=5))
    Random.seed!(8); yr = rp_quiet(() -> rand_ppd(Random.default_rng(), out, input, xb, wb; burn=5))
    @test yg == yr && size(yg) == (3, S - 5)
    @test size(rp_quiet(() -> rand_ppd(out, input, wb; burn=5))) == (3, S - 5)
    ## the input output is unchanged
    @test length(out.out_dp) == S && out.sweep0 == 0
    ## out of range
    @test_throws ArgumentError rand_ppd(Xoshiro(1), out, input, xb, wb; burn=S)
    @test_throws ArgumentError rand_ppd(Xoshiro(1), out, input, xb, wb; burn=-1)
    @test_throws ArgumentError rand_ppd(out, input, xb, wb; burn=S + 3)
end

@testset "rand_ppd burn: warnings as in effects" begin
    ## marginal: collapsed_adapt = 4 and burnin_hold = 3, so the first 4 sweeps are burn-in
    input, out = rp_chain("marginal")
    xb, wb = mean_covariates(input)
    for b in 0:3
        logs = rp_warns(() -> rand_ppd(Xoshiro(1), out, input, xb, wb; burn=b))
        @test length(logs) == 1 && startswith(logs[1], "rand_ppd: collapsed_move = :all") && occursin("Use burn >= 4", logs[1])
    end
    @test isempty(rp_warns(() -> rand_ppd(Xoshiro(1), out, input, xb, wb; burn=4)))
    @test isempty(rp_warns(() -> rand_ppd(Xoshiro(1), out, input, xb, wb; burn=8)))
    ## the effects message keeps its "effects:" start
    logs = rp_warns(() -> effects(out, input; rng=Xoshiro(1), n_g0=2, burn=1))
    @test length(logs) == 1 && startswith(logs[1], "effects: collapsed_move = :all")
    ## with thin = 2 the threshold is in saved draws: draw s is sweep 2s
    input2, out2 = rp_chain("marginal"; thin=2)
    @test length(rp_warns(() -> rand_ppd(Xoshiro(1), out2, input2, xb, wb; burn=1))) == 1
    @test isempty(rp_warns(() -> rand_ppd(Xoshiro(1), out2, input2, xb, wb; burn=2)))
    ## no adaptive or held sweeps: no warning at burn = 0
    inputd, outd = rp_chain("dpm")
    @test isempty(rp_warns(() -> rand_ppd(Xoshiro(1), outd, inputd, xb, wb)))
end

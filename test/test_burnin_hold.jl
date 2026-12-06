# test/test_burnin_hold.jl -- Phase 7 (F6): the burn-in hold, InputParams(burnin_hold = H).
# During sweeps 1..H of a marginal chain the shared slopes b and (m, tau2) are held at a
# one-cluster fit; after H the sweep is marginal_sweep! unchanged (docs/briefs/phase7_f6_brief.md).
using Test, CausalMixtures, LinearAlgebra, Random, Statistics
isdefined(Main, :TestHelpers) || include("TestHelpers.jl")
using .TestHelpers
const CMB = CausalMixtures

const BH_DATA = generate_hedonic_data(120, 5)
const BH_RAW = CMB.RawData(BH_DATA.formulas.formula_y, BH_DATA.formulas.formula_d, BH_DATA.df)
const BH_PR = setup_default_priors(BH_RAW; J=3)

bh_params(; M=20, kw...) = CMB.InputParams(; M=M, scale_data=(true, true), verbose=false, model="marginal",
                                           collapsed_adapt=15, kw...)
bh_quiet(f) = Test.collect_test_logs(f; min_level=Base.CoreLogging.Warn)[2]
bh_logs(f) = [string(l.message) for l in first(Test.collect_test_logs(f; min_level=Base.CoreLogging.Warn))]

## a fresh chain: (state, input, out, rng) after dpm_init
function bh_init(p; seed=21, raw=BH_RAW, pr=BH_PR)
    rng = Xoshiro(seed)
    st, input, out = bh_quiet(() -> CMB.dpm_init(raw, pr, p; rng=rng))
    return st, input, out, rng
end

## everything a sweep can change, for bit-for-bit comparisons
bh_snap(st) = (st.state_dp.labels, st.state_dp.njs, st.state_dp.J, st.state_dp.alpha, st.state_dp.members,
               [t.beta for t in st.state_theta], [t.Sigma for t in st.state_theta],
               st.state_data.dstar, st.state_data.y1, st.state_data.y0,
               st.state_hyper.m, st.state_hyper.tau2, st.state_hyper.r,
               st.state_sampler.collapsed.Cinv, st.state_sampler.collapsed.lambda, st.state_sampler.collapsed.nhess,
               st.state_sampler.collapsed.acc, st.state_sampler.collapsed.prop, st.state_sampler.collapsed.acc_adapt,
               st.state_sampler.collapsed.prop_adapt, st.state_sampler.batch_m)
bh_outsnap(out) = ([[t.beta for t in th] for th in out.out_theta], [[t.Sigma for t in th] for th in out.out_theta],
                   [d.njs for d in out.out_dp], [d.alpha for d in out.out_dp], out.out_hyper, out.out_sep, out.out_r)

## the sweep as it was before Phase 7 (no labels / hold keywords), step for step
function bh_ref_sweep!(rng, state, input, D; sweep)
    CMB.sync_hyper!(state, D)
    CMB.update_marginal_labels!(rng, state, input, D; r2=input.params.label_step == :r2)
    CMB.update_marginal_coefs!(rng, state, D)
    CMB.update_global_slopes!(rng, state, D)
    input.params.ridge_block ? CMB.update_marginal_ridge!(rng, state, input, D) : CMB.update_marginal_sigmas!(rng, state, input)
    input.params.collapsed_move != :none && CMB.collapsed_move!(rng, state, input, D; sweep=sweep)
    CMB.marginal_latent!(rng, state, input)
    input.priors.prior_dp.alpha_shape != 0.0 && CMB.update_alpha!(rng, state, input)
    D.hier && CMB.update_hyper!(rng, state, D)
    input.params.sigma_scale == :hier && CMB.update_sigma_scale!(rng, state, input)
    return state
end

## the one-cluster fit by hand, from the adopted spec
function bh_ref_fit(rng, st, input)
    frng = Xoshiro(rand(rng, UInt64))
    fs = deepcopy(st)
    n = input.dims.n
    fs.state_dp.labels .= 1; fs.state_dp.njs = [n]; fs.state_dp.J = 1
    CMB.rebuild_members!(fs.state_dp)
    th = CMB.StateTheta()
    CMB.sample_prior_theta!(frng, th, input.priors.prior_theta, 1)
    fs.state_theta = th
    fs.state_sampler.collapsed = CMB.CollapsedAdapt(5)
    D = DesignA(input)
    bs, ms, ts = Vector{Float64}[], Vector{Float64}[], Vector{Float64}[]
    for sw in 1:300
        CMB.sync_hyper!(fs, D)
        CMB.update_marginal_coefs!(frng, fs, D)
        CMB.update_global_slopes!(frng, fs, D)
        CMB.update_marginal_sigmas!(frng, fs, input)
        CMB.collapsed_move!(frng, fs, input, D; sweep=sw)
        CMB.marginal_latent!(frng, fs, input)
        input.priors.prior_dp.alpha_shape != 0.0 && CMB.update_alpha!(frng, fs, input)
        CMB.update_hyper!(frng, fs, D)
        CMB.update_sigma_scale!(frng, fs, input)
        @assert fs.state_dp.J == 1
        sw > 100 || continue
        push!(bs, fs.state_theta[1].beta[D.gidx]); push!(ms, copy(fs.state_hyper.m)); push!(ts, copy(fs.state_hyper.tau2))
    end
    return (b=sum(bs) ./ 200, m=sum(ms) ./ 200, tau2=sum(ts) ./ 200, lambda=fs.state_sampler.collapsed.lambda, prop_adapt=fs.state_sampler.collapsed.prop_adapt)
end

@testset "burn-in hold: InputParams field, defaults, validation" begin
    @test CMB.InputParams().burnin_hold == 0
    for model in ("marginal", "gaussian", "dpm", "blocked", "fmn")
        @test CMB.InputParams(model=model).burnin_hold == 0
    end
    @test CMB.InputParams(model="marginal", burnin_hold=500).burnin_hold == 500
    @test_throws ArgumentError CMB.InputParams(burnin_hold=-1)
    ## the positional forms give 0: pre-4g (14 arguments), 4g-6f (17), and the 3-argument form
    q14 = CMB.InputParams(10, (true, true), false, "marginal", 1, 0, :common, :r2, false, true, false, :hier, 2.0, 2 / 0.153)
    q17 = CMB.InputParams(10, (true, true), false, "marginal", 1, 0, :common, :r2, false, true, false, :hier, 2.0, 2 / 0.153,
                          :all, 1, 1000)
    q18 = CMB.InputParams(10, (true, true), false, "marginal", 1, 0, :common, :r2, false, true, false, :hier, 2.0, 2 / 0.153,
                          :all, 1, 1000, 7)
    @test q14.burnin_hold == 0 && q17.burnin_hold == 0 && q17.collapsed_move == :all && q18.burnin_hold == 7
    @test CMB.InputParams(5, (false, false), false).burnin_hold == 0
    @test_throws ArgumentError CMB.InputParams(10, (true, true), false, "marginal", 1, 0, :common, :r2, false, true, false, :hier,
                                               2.0, 2 / 0.153, :all, 1, 1000, -3)

    ## ArgumentError at dpm_init unless marginal, slopes = :common and hierarchical = true
    for kw in ((slopes=:cluster,), (hierarchical=false,), (slopes=:cluster, hierarchical=false))
        p = bh_params(; burnin_hold=5, kw...)
        pr = setup_default_priors(BH_RAW; J=3, slopes=p.slopes)
        err = try CMB.dpm_init(BH_RAW, pr, p); nothing catch e; e end
        @test err isa ArgumentError && occursin("burnin_hold", err.msg) && occursin("slopes = :common and hierarchical = true", err.msg)
        p.burnin_hold = 0
        @test bh_quiet(() -> CMB.dpm_init(BH_RAW, pr, p)) isa Tuple
    end
    for model in ("gaussian", "dpm", "blocked", "fmn")
        p = CMB.InputParams(M=5, verbose=false, model=model, burnin_hold=5)
        pr = setup_default_priors(BH_RAW; J = model == "gaussian" ? 1 : 3, slopes=:cluster)
        @test_throws ArgumentError CMB.dpm_init(BH_RAW, pr, p)
    end
    ## a hold set after dpm_init on a model without one: dpm! throws before sampling
    p = bh_params(; slopes=:cluster, hierarchical=false)
    st, input, out, rng = bh_init(p; pr=setup_default_priors(BH_RAW; J=3, slopes=:cluster))
    input.params.burnin_hold = 5
    @test_throws ArgumentError CMB.dpm!(st, input, out; rng=rng)
    @test st.state_sampler.batch_m == 0
end

@testset "burn-in hold: the default path is bit-identical" begin
    ## dpm! with the defaults (no burnin_hold keyword), with burnin_hold = 0, and the pre-Phase-7
    ## sweep step for step give the same chain
    runs = map((NamedTuple(), (burnin_hold=0,))) do kw
        st, input, out, rng = bh_init(bh_params(; M=25, kw...))
        st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
        (bh_snap(st), bh_outsnap(out), rand(rng))
    end
    @test runs[1] == runs[2]
    st, input, _, rng = bh_init(bh_params(; M=25))
    D = DesignA(input)
    for sw in 1:25
        bh_ref_sweep!(rng, st, input, D; sweep=sw)
    end
    st.state_sampler.batch_m = 25
    @test bh_snap(st) == runs[1][1] && rand(rng) == runs[1][3]
    ## marginal_sweep! with labels = true, hold = false passed explicitly is the default sweep
    sa, input, _, ra = bh_init(bh_params())
    sb, _, _, rb = bh_init(bh_params())
    Da, Db = DesignA(input), DesignA(input)
    for sw in 1:6
        CMB.marginal_sweep!(ra, sa, input, Da; sweep=sw)
        CMB.marginal_sweep!(rb, sb, input, Db; sweep=sw, labels=true, hold=false)
    end
    @test bh_snap(sa) == bh_snap(sb) && rand(ra) == rand(rb)
    ## burnin_hold = 0 changes nothing for slopes = :cluster / hierarchical = false either
    prc = setup_default_priors(BH_RAW; J=3, slopes=:cluster)
    runs = map((NamedTuple(), (burnin_hold=0,))) do kw
        st, input, out, rng = bh_init(bh_params(; M=10, slopes=:cluster, hierarchical=false, kw...); pr=prc)
        st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
        (bh_snap(st), bh_outsnap(out))
    end
    @test runs[1] == runs[2]
end

@testset "burn-in hold: the one-cluster fit" begin
    st, input, _, rng = bh_init(bh_params(; burnin_hold=10))
    st0, r0 = deepcopy(st), copy(rng)
    fit = CMB.burnin_fit(rng, st, input)
    ## it leaves the chain's state (labels, latents, theta, hyper, adaptation) unchanged ...
    @test bh_snap(st) == bh_snap(st0)
    @test st.state_sampler.collapsed.Cinv == Matrix(1.0I, 5, 5) && st.state_sampler.collapsed.nhess == 0
    ## ... and takes exactly one UInt64 from the chain's RNG
    rand(r0, UInt64)
    @test rand(rng) == rand(r0)
    ## the spec by hand: deepcopy, one cluster, theta as dpm_init draws it for J = 1, its own
    ## adaptation (sweeps 1-300, so the move adapts), means over sweeps 101-300
    st, input, _, rng = bh_init(bh_params(; burnin_hold=10))
    ref = bh_ref_fit(copy(rng), st, input)
    fit = CMB.burnin_fit(rng, st, input)
    @test fit.b == ref.b && fit.m == ref.m && fit.tau2 == ref.tau2
    @test ref.lambda != 1.0 && ref.prop_adapt > 0                # the fit's own move adapted (sweeps 1-15)
    @test length(fit.b) == length(DesignA(input).gidx) && all(>(0), fit.tau2)
    @test CMB.BURNIN_FIT_SWEEPS == 300 && CMB.BURNIN_FIT_AVG == 101:300
    ## determinism: the same seed gives the same fit and the same chain
    fits = [CMB.burnin_fit(bh_init(bh_params(; burnin_hold=10))[4], bh_init(bh_params(; burnin_hold=10))[1], input) for _ in 1:2]
    @test fits[1] == fits[2]
    runs = map(1:2) do _
        s, i, o, r = bh_init(bh_params(; burnin_hold=10))
        s, i, o = bh_quiet(() -> CMB.dpm!(s, i, o; rng=r))
        (bh_snap(s), bh_outsnap(o))
    end
    @test runs[1] == runs[2]
    ## another seed, another fit
    @test CMB.burnin_fit(Xoshiro(99), st, input).b != fit.b
end

@testset "burn-in hold: held during sweeps 1..H, standard sweeps after" begin
    H, K = 12, 8
    st, input, out, rng = bh_init(bh_params(; M=H + K, burnin_hold=H))
    fit = CMB.burnin_fit(copy(rng), st, input)
    D = DesignA(input)
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    @test length(out.out_dp) == H + K
    for s in 1:H
        @test all(th -> th.beta[D.gidx] == fit.b, out.out_theta[s])
        @test out.out_hyper[s] == vcat(fit.m, fit.tau2)
    end
    ## they move from sweep H + 1 on
    @test out.out_theta[H + 1][1].beta[D.gidx] != fit.b
    @test out.out_hyper[H + 1][1:3] != fit.m && out.out_hyper[H + 1][4:6] != fit.tau2
    @test length(unique(out.out_hyper[(H + 1):end])) == K
    ## everything else runs during the hold: labels, cluster intercepts, Sigma, latents, alpha, r
    @test length(unique([o.njs for o in out.out_dp[1:H]])) > 1
    @test length(unique([o.alpha for o in out.out_dp[1:H]])) > 1
    @test length(unique(out.out_r[1:H])) == H
    @test length(unique([o[1].Sigma for o in out.out_theta[1:H]])) == H
    @test length(unique([o[1].beta[D.cidx] for o in out.out_theta[1:H]])) == H

    ## after H: dpm! is marginal_sweep! (defaults) from the same state and RNG, bit for bit
    p = bh_params(; M=H, burnin_hold=H)
    st, input, out, rng = bh_init(p)
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))           # sweeps 1..H, held
    s2, r2 = deepcopy(st), copy(rng)
    input.params.M = K
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, CMB.GibbsOut(0); rng=rng)) # sweeps H+1..H+K
    D2 = DesignA(input)
    for sw in (H + 1):(H + K)
        CMB.marginal_sweep!(r2, s2, input, D2; sweep=sw)
    end
    s2.state_sampler.batch_m = H + K
    @test bh_snap(st) == bh_snap(s2) && rand(rng) == rand(r2)
    ## and the pre-Phase-7 sweep step for step
    st, input, out, rng = bh_init(bh_params(; M=H, burnin_hold=H))
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    s3, r3 = deepcopy(st), copy(rng)
    input.params.M = K
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, CMB.GibbsOut(0); rng=rng))
    D3 = DesignA(input)
    for sw in (H + 1):(H + K)
        bh_ref_sweep!(r3, s3, input, D3; sweep=sw)
    end
    s3.state_sampler.batch_m = H + K
    @test bh_snap(st) == bh_snap(s3)
    ## the held sweeps are marginal_sweep!(...; hold = true) after the fit is set
    st, input, out, rng = bh_init(bh_params(; M=H, burnin_hold=H))
    s4, r4 = deepcopy(st), copy(rng)
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    D4 = DesignA(input)
    CMB.set_burnin_fit!(s4, input, D4, CMB.burnin_fit(r4, s4, input))
    for sw in 1:H
        CMB.marginal_sweep!(r4, s4, input, D4; sweep=sw, hold=true)
    end
    s4.state_sampler.batch_m = H
    @test bh_snap(st) == bh_snap(s4) && rand(rng) == rand(r4)
end

@testset "burn-in hold: continuation across dpm! calls inside the hold" begin
    H = 12
    ref1 = begin
        st, input, out, rng = bh_init(bh_params(; M=20, burnin_hold=H))
        st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
        (bh_snap(st), bh_outsnap(out), rand(rng))
    end
    ## split 5 + 4 + 11 (two calls inside the hold, one across its end), appended into one output:
    ## the dpm_chain! path
    st, input, out, rng = bh_init(bh_params(; M=5, burnin_hold=H))
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    input.params.M = 4
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    @test st.state_sampler.chain && st.state_sampler.batch_m == 9
    input.params.M = 11
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    @test (bh_snap(st), bh_outsnap(out), rand(rng)) == ref1
    ## the same split with a fresh output per call (sweep0 set by dpm!)
    st, input, out, rng = bh_init(bh_params(; M=5, burnin_hold=H))
    outs = CMB.GibbsOut[]
    for M in (5, 4, 11)
        input.params.M = M
        o = CMB.GibbsOut(0)
        st, input, o = bh_quiet(() -> CMB.dpm!(st, input, o; rng=rng))
        push!(outs, o)
    end
    @test [o.sweep0 for o in outs] == [0, 5, 9]
    @test bh_snap(st) == ref1[1] && rand(rng) == ref1[3]
    @test reduce(vcat, [o.out_hyper for o in outs]) == ref1[2][5]
    ## burnin_hold set after the chain started (batch_m > 0): no fit; sweeps <= H hold the current values
    st, input, out, rng = bh_init(bh_params(; M=4))
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    D = DesignA(input)
    b0, h0 = st.state_theta[1].beta[D.gidx], vcat(st.state_hyper.m, st.state_hyper.tau2)
    input.params.burnin_hold, input.params.M = 8, 6
    o2 = CMB.GibbsOut(0)
    st, input, o2 = bh_quiet(() -> CMB.dpm!(st, input, o2; rng=rng))        # sweeps 5-10
    @test all(s -> o2.out_theta[s][1].beta[D.gidx] == b0 && o2.out_hyper[s] == h0, 1:4)   # sweeps 5-8
    @test o2.out_hyper[5] != h0
    ## a call with M = 0 before the first sweep computes no fit and takes nothing from the RNG
    st, input, out, rng = bh_init(bh_params(; M=0, burnin_hold=H))
    r0 = copy(rng)
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    @test rand(rng) == rand(r0) && st.state_sampler.batch_m == 0
end

@testset "burn-in hold: test = true turns it off" begin
    runs = map((0, 10)) do H
        st, input, out, rng = bh_init(bh_params(; M=15, burnin_hold=H))
        logs = bh_logs(() -> CMB.dpm!(st, input, out; test=true, rng=rng))
        (bh_snap(st), [o[1].beta for o in out.out_theta], rand(rng), logs)
    end
    @test runs[1][1:3] == runs[2][1:3]
    @test !any(m -> occursin("burnin_hold", m), runs[2][4])
end

@testset "burn-in hold: warnings at the new threshold" begin
    nhold(logs) = count(m -> occursin("(burnin_hold) held sweeps", m), logs)
    nmove(logs) = count(m -> occursin("adaptive sweeps, which are not draws", m), logs)
    neff(logs) = count(m -> startswith(m, "effects: "), logs)
    ## (a) dpm!: collapsed_adapt = 6 < burnin_hold = 10
    st, input, out, rng = bh_init(bh_params(; M=5, burnin_hold=10, collapsed_adapt=6))
    logs = bh_logs(() -> CMB.dpm!(st, input, CMB.GibbsOut(0); rng=rng))        # sweeps 1-5: both apply
    @test nhold(logs) == 1 && nmove(logs) == 0
    @test occursin("collapsed_adapt", only(filter(m -> occursin("burnin_hold", m), logs))) &&
          occursin("past sweep 10", only(filter(m -> occursin("burnin_hold", m), logs)))
    input.params.M = 3
    logs = bh_logs(() -> CMB.dpm!(st, input, CMB.GibbsOut(0); rng=rng))        # sweeps 6-8: the hold only
    @test nhold(logs) == 1 && !occursin("collapsed_adapt", only(filter(m -> occursin("burnin_hold", m), logs)))
    input.params.M = 2
    logs = bh_logs(() -> CMB.dpm!(st, input, CMB.GibbsOut(0); rng=rng))        # sweeps 9-10: still held
    @test nhold(logs) == 1
    input.params.M = 1
    logs = bh_logs(() -> CMB.dpm!(st, input, CMB.GibbsOut(0); rng=rng))        # sweep 11: past both
    @test nhold(logs) == 0 && nmove(logs) == 0
    ## collapsed_adapt = 15 > burnin_hold = 10: past the hold, the move's message alone
    st, input, out, rng = bh_init(bh_params(; M=12, burnin_hold=10, collapsed_adapt=15))
    logs = bh_logs(() -> CMB.dpm!(st, input, out; rng=rng))
    @test nhold(logs) == 0 && nmove(logs) == 1 && occursin("past sweep 15", only(filter(m -> occursin("adaptive sweeps", m), logs)))
    ## the move off, the hold on
    st, input, out, rng = bh_init(bh_params(; M=8, burnin_hold=10, collapsed_move=:none))
    logs = bh_logs(() -> CMB.dpm!(st, input, out; rng=rng))
    @test nhold(logs) == 1 && nmove(logs) == 0 && !occursin("collapsed", only(filter(m -> occursin("burnin_hold", m), logs)))
    input.params.M = 3
    @test nhold(bh_logs(() -> CMB.dpm!(st, input, CMB.GibbsOut(0); rng=rng))) == 0   # sweeps 9-11

    ## (b) effects: the first kept draw (sweep burn + 1 here) must be past max(collapsed_adapt, burnin_hold)
    st, input, out, rng = bh_init(bh_params(; M=20, burnin_hold=10, collapsed_adapt=6))
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    for (burn, w) in ((0, 1), (5, 1), (9, 1), (10, 0), (15, 0))
        @test neff(bh_logs(() -> CMB.effects(out, input; rng=Xoshiro(1), burn=burn, n_g0=0))) == w
    end
    m0 = only(bh_logs(() -> CMB.effects(out, input; rng=Xoshiro(1), burn=2, n_g0=0)))     # sweep 3: both
    m7 = only(bh_logs(() -> CMB.effects(out, input; rng=Xoshiro(1), burn=7, n_g0=0)))     # sweep 8: the hold only
    @test occursin("collapsed_move", m0) && occursin("burnin_hold = 10", m0) && occursin("Use burn >= 10", m0)
    @test !occursin("collapsed_move", m7) && occursin("burnin_hold = 10", m7) && occursin("Use burn >= 10", m7)
    ## with thin = 2 and the move off: draw s is sweep 2s, held up to s = 5
    st, input, out, rng = bh_init(bh_params(; M=20, thin=2, burnin_hold=10, collapsed_move=:none))
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    @test neff(bh_logs(() -> CMB.effects(out, input; rng=Xoshiro(1), burn=4, n_g0=0))) == 1
    @test neff(bh_logs(() -> CMB.effects(out, input; rng=Xoshiro(1), burn=5, n_g0=0))) == 0
    ## the move's own message is unchanged when the hold does not apply
    st, input, out, rng = bh_init(bh_params(; M=20, burnin_hold=4, collapsed_adapt=8))
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    m5 = only(bh_logs(() -> CMB.effects(out, input; rng=Xoshiro(1), burn=5, n_g0=0)))
    @test startswith(m5, "effects: collapsed_move = :all adapts its proposal during the chain's first 8 sweeps, which") &&
          !occursin("burnin_hold", m5)

    ## (c) dpm_init: burnin_hold >= collapsed_adapt with the move on warns (not an error)
    whold(p) = count(m -> occursin(">= collapsed_adapt", m), bh_logs(() -> CMB.dpm_init(BH_RAW, BH_PR, p)))
    @test whold(bh_params(; burnin_hold=15, collapsed_adapt=15)) == 1
    @test whold(bh_params(; burnin_hold=20, collapsed_adapt=15)) == 1
    @test whold(bh_params(; burnin_hold=14, collapsed_adapt=15)) == 0
    @test whold(bh_params(; burnin_hold=20, collapsed_adapt=0)) == 0         # no adaptation at all
    @test whold(bh_params(; burnin_hold=20, collapsed_move=:none)) == 0
    @test whold(bh_params(; burnin_hold=0)) == 0
end

@testset "burn-in hold: smoke runs with $(kw)" for kw in ((ridge_block=true,), (label_step=:augmented,), (sigma23_step=true,),
                                                          (collapsed_move=:outcome,), (collapsed_move=:none,))
    H = 8
    st, input, out, rng = bh_init(bh_params(; M=16, burnin_hold=H, kw...))
    D = DesignA(input)
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    @test length(out.out_dp) == 16 && st.state_sampler.batch_m == 16
    b1, h1 = out.out_theta[1][1].beta[D.gidx], out.out_hyper[1]
    @test all(s -> all(th -> th.beta[D.gidx] == b1, out.out_theta[s]) && out.out_hyper[s] == h1, 1:H)
    @test out.out_hyper[H + 1] != h1 && out.out_theta[H + 1][1].beta[D.gidx] != b1
    @test all(isfinite, reduce(vcat, out.out_hyper)) && all(isfinite, st.state_data.dstar)
    e = bh_quiet(() -> CMB.effects(out, input; rng=Xoshiro(2), burn=H, n_g0=0))
    @test all(isfinite, e.pate) && all(isfinite, e.patu)
end

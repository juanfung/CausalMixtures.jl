# test/test_burnin_hold.jl -- Phase 7 (F6): the burn-in hold, InputParams(burnin_hold = H).
# During sweeps 1..H of a marginal chain the shared slopes b and (m, tau2) are held at a
# one-cluster fit; after H the sweep is marginal_sweep! unchanged (docs/briefs/phase7_f6_brief.md).
# Stage 6 (docs/briefs/phase7_flip_brief.md): the keyword default is burnin_hold = :auto, which
# hold_sweeps resolves to 500 for marginal, :common, hierarchical and to 0 otherwise.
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
    ## Phase 7 stage 6: the keyword default is :auto, for every model
    @test CMB.InputParams().burnin_hold === :auto
    for model in ("marginal", "gaussian", "dpm", "blocked", "fmn")
        @test CMB.InputParams(model=model).burnin_hold === :auto
    end
    @test CMB.InputParams(model="marginal", burnin_hold=500).burnin_hold === 500
    @test CMB.InputParams(model="marginal", burnin_hold=Int32(7)).burnin_hold === 7      # any Integer, stored as Int64
    @test CMB.InputParams(model="marginal", burnin_hold=UInt8(3)).burnin_hold === 3
    @test CMB.AUTO_HOLD == 500
    ## the positional forms give 0: pre-4g (14 arguments), 4g-6f (17), and the 3-argument form
    q14 = CMB.InputParams(10, (true, true), false, "marginal", 1, 0, :common, :r2, false, true, false, :hier, 2.0, 2 / 0.153)
    q17 = CMB.InputParams(10, (true, true), false, "marginal", 1, 0, :common, :r2, false, true, false, :hier, 2.0, 2 / 0.153,
                          :all, 1, 1000)
    q18 = CMB.InputParams(10, (true, true), false, "marginal", 1, 0, :common, :r2, false, true, false, :hier, 2.0, 2 / 0.153,
                          :all, 1, 1000, 7)
    q18a = CMB.InputParams(10, (true, true), false, "marginal", 1, 0, :common, :r2, false, true, false, :hier, 2.0, 2 / 0.153,
                           :all, 1, 1000, :auto)
    @test q14.burnin_hold === 0 && q17.burnin_hold === 0 && q17.collapsed_move == :all && q18.burnin_hold === 7
    @test q18a.burnin_hold === :auto && CMB.hold_sweeps(q18a) == 500
    @test CMB.hold_sweeps(q14) == 0 && CMB.hold_sweeps(q17) == 0
    q3 = CMB.InputParams(5, (false, false), false)
    @test q3.burnin_hold === 0 && q3.model == "dpm"
    q3.model = "marginal"                                    # an explicit 0 stays 0 after a mutation
    @test CMB.hold_sweeps(q3) == 0

    ## hold_sweeps: :auto gives 500 for marginal, :common, hierarchical, and 0 for everything else
    for model in ("marginal", "gaussian", "dpm", "blocked", "fmn"), slopes in (:common, :cluster), hier in (true, false)
        p = CMB.InputParams(model=model, slopes=slopes, hierarchical=hier)
        @test CMB.hold_sweeps(p) == (model == "marginal" && slopes == :common && hier ? 500 : 0)
        @test CMB.hold_sweeps(CMB.InputParams(model=model, slopes=slopes, hierarchical=hier, burnin_hold=0)) == 0
    end
    @test CMB.hold_sweeps(CMB.InputParams(model="marginal", burnin_hold=12)) == 12
    @test CMB.hold_sweeps(CMB.InputParams(model="dpm", burnin_hold=12)) == 12          # explicit: as given (dpm_init throws)
    @test CMB.hold_label(CMB.InputParams(model="marginal")) == "burnin_hold = :auto (500)"
    @test CMB.hold_label(CMB.InputParams(model="dpm")) == "burnin_hold = :auto (0)"
    @test CMB.hold_label(CMB.InputParams(model="marginal", burnin_hold=12)) == "burnin_hold = 12"

    ## invalid values: the constructors throw on anything but an integer >= 0 or :auto
    for v in (-1, 1.5, 500.0, true, :foo, :none, "500", nothing)
        @test_throws ArgumentError CMB.InputParams(model="marginal", burnin_hold=v)
    end
    for v in (-3, :foo, 2.5)
        @test_throws ArgumentError CMB.InputParams(10, (true, true), false, "marginal", 1, 0, :common, :r2, false, true, false,
                                                   :hier, 2.0, 2 / 0.153, :all, 1, 1000, v)
    end

    ## ArgumentError at dpm_init for an explicit H > 0 unless marginal, slopes = :common and hierarchical = true
    for kw in ((slopes=:cluster,), (hierarchical=false,), (slopes=:cluster, hierarchical=false))
        p = bh_params(; burnin_hold=5, kw...)
        pr = setup_default_priors(BH_RAW; J=3, slopes=p.slopes)
        err = try CMB.dpm_init(BH_RAW, pr, p); nothing catch e; e end
        @test err isa ArgumentError && occursin("burnin_hold = 5", err.msg) && occursin("slopes = :common and hierarchical = true", err.msg)
        p.burnin_hold = 0
        @test bh_quiet(() -> CMB.dpm_init(BH_RAW, pr, p)) isa Tuple
        p.burnin_hold = :auto                                # :auto out of scope: no error
        @test bh_quiet(() -> CMB.dpm_init(BH_RAW, pr, p)) isa Tuple
    end
    for model in ("gaussian", "dpm", "blocked", "fmn")
        pr = setup_default_priors(BH_RAW; J = model == "gaussian" ? 1 : 3, slopes=:cluster)
        p = CMB.InputParams(M=5, verbose=false, model=model, burnin_hold=5)
        @test_throws ArgumentError CMB.dpm_init(BH_RAW, pr, p)
        p = CMB.InputParams(M=5, verbose=false, model=model)       # the default :auto: no error
        @test bh_quiet(() -> CMB.dpm_init(BH_RAW, pr, p)) isa Tuple
    end
    ## a hold set after dpm_init on a model without one: dpm! throws before sampling
    p = bh_params(; slopes=:cluster, hierarchical=false)
    st, input, out, rng = bh_init(p; pr=setup_default_priors(BH_RAW; J=3, slopes=:cluster))
    input.params.burnin_hold = 5
    @test_throws ArgumentError CMB.dpm!(st, input, out; rng=rng)
    @test st.state_sampler.batch_m == 0
end

@testset "burn-in hold: invalid values set by mutation" begin
    p = bh_params()
    p.burnin_hold = Int32(9)                                 # any Integer is stored as Int64
    @test p.burnin_hold === 9
    p.burnin_hold = UInt16(4)
    @test p.burnin_hold === 4
    @test_throws MethodError (p.burnin_hold = 1.5)          # not an Integer or a Symbol: no conversion
    @test p.burnin_hold === 4
    for v in (:foo, -2)
        p = bh_params(; M=5)
        p.burnin_hold = v
        @test_throws ArgumentError CMB.hold_sweeps(p)
        @test_throws ArgumentError CMB.check_burnin_hold(p)
        @test_throws ArgumentError CMB.dpm_init(BH_RAW, BH_PR, p)
        ## set after dpm_init: dpm! throws before sampling, and effects (its warning reads the hold) too
        st, input, out, rng = bh_init(bh_params(; M=5, burnin_hold=0))
        st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
        input.params.burnin_hold = v
        @test_throws ArgumentError CMB.dpm!(st, input, CMB.GibbsOut(0); rng=rng)
        @test st.state_sampler.batch_m == 5
        @test_throws ArgumentError CMB.effects(out, input; rng=Xoshiro(1), n_g0=0)
    end
end

@testset "burn-in hold: :auto follows a mutation of model, slopes or hierarchical" begin
    prc = setup_default_priors(BH_RAW; J=3, slopes=:cluster)
    ## built for marginal (:auto -> 500), then slopes = :cluster or hierarchical = false: no error, no
    ## hold, bit-identical to burnin_hold = 0 with the same mutation
    for (kw, pr) in (((slopes=:cluster,), prc), ((hierarchical=false,), BH_PR), ((slopes=:cluster, hierarchical=false), prc))
        runs = map((:auto, 0)) do h
            p = bh_params(; M=12, burnin_hold=h)
            @test CMB.hold_sweeps(p) == (h === :auto ? 500 : 0)
            for (f, v) in pairs(kw)
                setproperty!(p, f, v)
            end
            @test CMB.hold_sweeps(p) == 0
            st, input, out, rng = bh_init(p; pr=pr)
            logs = bh_logs(() -> CMB.dpm!(st, input, out; rng=rng))
            input.params.M = 5                                # continued: still no hold, no error
            st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
            (bh_snap(st), bh_outsnap(out), rand(rng), count(m -> occursin("burnin_hold", m), logs))
        end
        @test runs[1] == runs[2]
        @test runs[1][4] == 0
    end
    ## the same mutation after dpm_init (the chain built in scope): dpm! runs without a hold
    st, input, out, rng = bh_init(bh_params(; M=10))
    input.params.hierarchical = false
    s2, i2, o2, r2 = bh_init(bh_params(; M=10, burnin_hold=0))
    i2.params.hierarchical = false
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    s2, i2, o2 = bh_quiet(() -> CMB.dpm!(s2, i2, o2; rng=r2))
    @test bh_snap(st) == bh_snap(s2) && bh_outsnap(out) == bh_outsnap(o2) && rand(rng) == rand(r2)
    ## with an explicit Int the same mutations still throw, at dpm_init and at dpm!
    for (kw, pr) in (((slopes=:cluster,), prc), ((hierarchical=false,), BH_PR), ((model="gaussian",), nothing))
        p = bh_params(; burnin_hold=500)
        for (f, v) in pairs(kw)
            setproperty!(p, f, v)
        end
        @test_throws ArgumentError CMB.check_burnin_hold(p)
        pr === nothing && continue
        err = try CMB.dpm_init(BH_RAW, pr, p); nothing catch e; e end
        @test err isa ArgumentError && occursin("burnin_hold = 500 needs", err.msg)
    end
    st, input, out, rng = bh_init(bh_params(; M=10, burnin_hold=500))
    input.params.slopes = :cluster
    @test_throws ArgumentError CMB.dpm!(st, input, out; rng=rng)
    @test st.state_sampler.batch_m == 0
    ## the README's example: built for dpm, then p.model = "marginal": the hold (resolved on read),
    ## but not the collapsed move or the learned scale (set by the keyword constructor)
    p = CMB.InputParams(M=20, scale_data=(true, true), verbose=false, model="dpm")
    p.model = "marginal"
    @test CMB.hold_sweeps(p) == 500 && p.collapsed_move == :none && p.sigma_scale == :fixed
    q = CMB.InputParams(M=20, scale_data=(true, true), verbose=false, model="dpm", burnin_hold=500)
    q.model = "marginal"
    runs = map((p, q)) do pp
        st, input, out, rng = bh_init(pp)
        st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
        (bh_snap(st), bh_outsnap(out), rand(rng))
    end
    @test runs[1] == runs[2]
    D = DesignA(bh_init(p)[2])
    @test all(s -> runs[1][2][1][s][1][D.gidx] == runs[1][2][1][1][1][D.gidx], 1:20)    # held throughout
end

@testset "burn-in hold: :auto is bit-identical to its resolved value" begin
    ## in scope: :auto == burnin_hold = 500 (a short chain, all of it held; and its continuation)
    runs = map((:auto, 500)) do h
        st, input, out, rng = bh_init(bh_params(; M=15, burnin_hold=h))
        st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
        input.params.M = 6
        st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
        e = bh_quiet(() -> CMB.effects(out, input; rng=Xoshiro(3), n_g0=0))
        (bh_snap(st), bh_outsnap(out), rand(rng), e.pate, e.patu)
    end
    @test runs[1] == runs[2]
    D = DesignA(bh_init(bh_params())[2])
    @test length(runs[1][2][1]) == 21 && all(s -> runs[1][2][1][s][1][D.gidx] == runs[1][2][1][1][1][D.gidx], 1:21)
    ## and it differs from no hold
    st, input, out, rng = bh_init(bh_params(; M=15, burnin_hold=0))
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    @test bh_outsnap(out)[1] != runs[1][2][1][1:15]
    ## out of scope: :auto == burnin_hold = 0, for marginal :cluster / non-hierarchical and for the other models
    prc = setup_default_priors(BH_RAW; J=3, slopes=:cluster)
    for (kw, pr) in (((slopes=:cluster,), prc), ((hierarchical=false,), BH_PR), ((slopes=:cluster, hierarchical=false), prc),
                     ((model="gaussian",), setup_default_priors(BH_RAW; J=1, slopes=:cluster)), ((model="dpm",), prc), ((model="blocked",), prc))
        runs = map((:auto, 0)) do h
            st, input, out, rng = bh_init(bh_params(; M=10, burnin_hold=h, kw...); pr=pr)
            st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
            (bh_outsnap(out), rand(rng))
        end
        @test runs[1] == runs[2]
    end
end

@testset "burn-in hold: burnin_hold = 0 is the plain kernel" begin
    ## dpm! with burnin_hold = 0 and the pre-Phase-7 sweep step for step give the same chain
    st, input, out, rng = bh_init(bh_params(; M=25, burnin_hold=0))
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    ref = (bh_snap(st), rand(rng))
    st, input, _, rng = bh_init(bh_params(; M=25, burnin_hold=0))
    D = DesignA(input)
    for sw in 1:25
        bh_ref_sweep!(rng, st, input, D; sweep=sw)
    end
    st.state_sampler.batch_m = 25
    @test bh_snap(st) == ref[1] && rand(rng) == ref[2]
    ## marginal_sweep! with labels = true, hold = false passed explicitly is the default sweep
    sa, input, _, ra = bh_init(bh_params())
    sb, _, _, rb = bh_init(bh_params())
    Da, Db = DesignA(input), DesignA(input)
    for sw in 1:6
        CMB.marginal_sweep!(ra, sa, input, Da; sweep=sw)
        CMB.marginal_sweep!(rb, sb, input, Db; sweep=sw, labels=true, hold=false)
    end
    @test bh_snap(sa) == bh_snap(sb) && rand(ra) == rand(rb)
end

@testset "burn-in hold: dpm_dump! and JLD2 under :auto" begin
    ## dpm_dump! continues a chain inside the :auto hold: the same chain as one dpm! call
    ref = begin
        st, input, out, rng = bh_init(bh_params(; M=10))
        st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
        (bh_snap(st), bh_outsnap(out), rand(rng))
    end
    st, input, out, rng = bh_init(bh_params(; M=5))
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    mktempdir() do dir
        res = nothing
        logs = bh_logs(() -> (res = CMB.dpm_dump!(st, input, out; fname="chain", dir=dir * "/", rng=rng)))
        st2, in2, out2 = res
        @test count(m -> occursin("burnin_hold = :auto (500)", m), logs) == 1         # still inside the hold
        @test st2.state_sampler.batch_m == 10 && out2.sweep0 == 5
        @test bh_snap(st2) == ref[1] && rand(rng) == ref[3]
        @test vcat(bh_outsnap(out)[1], bh_outsnap(out2)[1]) == ref[2][1]
        @test vcat(out.out_hyper, out2.out_hyper) == ref[2][5]
        ## the saved input round-trips with the :auto field
        sl, il, ol = CMB.dpm_load("chain", dir * "/")
        @test il.params.burnin_hold === :auto && CMB.hold_sweeps(il.params) == 500
        @test il.params.model == "marginal" && il.params.collapsed_adapt == 15
        @test bh_outsnap(ol) == bh_outsnap(out)
    end
    ## JLD2 round-trip of InputParams with :auto and with an Int, and a chain continued from it
    mktempdir() do dir
        f = joinpath(dir, "p.jld2")
        pa, pint = bh_params(; M=4), bh_params(; M=4, burnin_hold=12)
        JLD2.jldopen(io -> (io["pa"] = pa; io["pint"] = pint), f, "w")
        la, li = JLD2.jldopen(io -> (io["pa"], io["pint"]), f, "r")
        @test la isa CMB.InputParams && la.burnin_hold === :auto && CMB.hold_sweeps(la) == 500
        @test li isa CMB.InputParams && li.burnin_hold === 12
        @test all(fn -> getfield(la, fn) == getfield(pa, fn), fieldnames(CMB.InputParams))
        st, input, out, rng = bh_init(bh_params(; M=10))
        f2 = joinpath(dir, "chain.jld2")
        JLD2.jldopen(io -> (io["st"] = st; io["input"] = input), f2, "w")
        sl, il = JLD2.jldopen(io -> (io["st"], io["input"]), f2, "r")
        r2 = copy(rng)
        st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
        sl, il, ol = bh_quiet(() -> CMB.dpm!(sl, il, CMB.GibbsOut(0); rng=r2))
        @test bh_snap(st) == bh_snap(sl) && bh_outsnap(out) == bh_outsnap(ol)
    end
end

@testset "burn-in hold: warnings under the :auto default" begin
    defp(; kw...) = CMB.InputParams(; M=20, scale_data=(true, true), verbose=false, model="marginal", kw...)
    ## dpm! on a short default chain (M <= 500) warns, with the resolved number
    st, input, out, rng = bh_init(defp())
    logs = bh_logs(() -> CMB.dpm!(st, input, out; rng=rng))
    h = only(filter(m -> occursin("(burnin_hold) held sweeps", m), logs))
    @test startswith(h, "burnin_hold = :auto (500): the chain has run 20 sweeps, all within its first 500 (burnin_hold) held sweeps")
    @test occursin("collapsed_adapt", h) && occursin("past sweep 1000", h)     # the default collapsed_adapt = 1000 > 500
    @test !any(m -> occursin("adaptive sweeps, which are not draws", m), logs)  # one message, naming both
    ## out of scope the default never mentions the hold
    prc = setup_default_priors(BH_RAW; J=3, slopes=:cluster)
    st, input, out, rng = bh_init(defp(slopes=:cluster); pr=prc)
    @test !any(m -> occursin("burnin_hold", m), bh_logs(() -> CMB.dpm!(st, input, out; rng=rng)))

    ## dpm_init: the hold >= collapsed_adapt warning, with collapsed_adapt <= 500 under :auto
    whold(p) = filter(m -> occursin(">= collapsed_adapt", m), bh_logs(() -> CMB.dpm_init(BH_RAW, BH_PR, p)))
    @test startswith(only(whold(defp(collapsed_adapt=500))), "burnin_hold = :auto (500) >= collapsed_adapt = 500: ")
    @test length(whold(defp(collapsed_adapt=200))) == 1
    @test isempty(whold(defp(collapsed_adapt=501)))
    @test isempty(whold(defp()))                                                # the defaults: 1000 > 500
    @test isempty(whold(defp(collapsed_adapt=200, hierarchical=false)))         # out of scope: :auto is 0
    @test isempty(whold(defp(collapsed_adapt=200, collapsed_move=:none)))
    @test startswith(only(whold(defp(collapsed_adapt=200, burnin_hold=300))), "burnin_hold = 300 >= collapsed_adapt = 200: ")

    ## effects under the defaults with collapsed_move = :none and a small burn
    st, input, out, rng = bh_init(defp(collapsed_move=:none))
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    m = only(bh_logs(() -> CMB.effects(out, input; rng=Xoshiro(1), burn=5, n_g0=0)))
    @test startswith(m, "effects: burnin_hold = :auto (500) holds the shared slopes and (m, tau2) at a one-cluster fit during the chain's first 500 sweeps")
    @test occursin("Use burn >= 500, which needs a longer chain", m) && !occursin("collapsed_move", m)
    ## with the move on (the default), both reasons, the threshold collapsed_adapt = 1000
    st, input, out, rng = bh_init(defp())
    st, input, out = bh_quiet(() -> CMB.dpm!(st, input, out; rng=rng))
    m = only(bh_logs(() -> CMB.effects(out, input; rng=Xoshiro(1), burn=5, n_g0=0)))
    @test occursin("collapsed_move = :all", m) && occursin("burnin_hold = :auto (500) holds", m) && occursin("Use burn >= 1000", m)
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
    ## (pinned: the chain's first 4 sweeps run without a hold, which the :auto default would give)
    st, input, out, rng = bh_init(bh_params(; M=4, burnin_hold=0))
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

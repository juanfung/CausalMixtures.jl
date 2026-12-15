# test/test_save_load.jl -- dpm_save, dpm_dump!, dpm_load and dpm_combine_outputs
# (docs/briefs/code_fixes_brief.md, section 2). Tiny marginal chains: M = 5, burnin_hold = 3,
# collapsed_adapt = 4.
using Test, CausalMixtures, Random
isdefined(Main, :TestHelpers) || include("TestHelpers.jl")
using .TestHelpers
const CMS = CausalMixtures

const SL_DATA = generate_hedonic_data(120, 5)
const SL_RAW = CMS.RawData(SL_DATA.formulas.formula_y, SL_DATA.formulas.formula_d, SL_DATA.df)
const SL_PR = setup_default_priors(SL_RAW; J=3)

sl_params(; M=5) = CMS.InputParams(; M=M, scale_data=(true, true), verbose=false, model="marginal",
                                   burnin_hold=3, collapsed_adapt=4)
sl_quiet(f) = Test.collect_test_logs(f; min_level=Base.CoreLogging.Warn)[2]
sl_err(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : sprint(showerror, e) end

function sl_init(; M=5, seed=31)
    rng = Xoshiro(seed)
    st, input, out = sl_quiet(() -> CMS.dpm_init(SL_RAW, SL_PR, sl_params(; M=M); rng=rng))
    return st, input, out, rng
end

## dpm!, then two dpm_dump! and a dpm_save: batches 1:5, 6:10, 11:15 in one file
function sl_batches(dir)
    st, input, out, rng = sl_init()
    st, input, out = sl_quiet(() -> CMS.dpm!(st, input, out; rng=rng))
    b1 = out
    st, input, b2 = sl_quiet(() -> CMS.dpm_dump!(st, input, b1; fname="chain", dir=dir, rng=rng))
    st, input, b3 = sl_quiet(() -> CMS.dpm_dump!(st, input, b2; fname="chain", dir=dir, rng=rng))
    CMS.dpm_save(st, input, b3; fname="chain", dir=dir)
    return st, input, (b1, b2, b3)
end

@testset "save and load: round trip" begin
    st, input, out, rng = sl_init()
    st, input, out = sl_quiet(() -> CMS.dpm!(st, input, out; rng=rng))
    mktempdir() do dir
        path = CMS.dpm_save(st, input, out; fname="rt", dir=dir)
        @test path == joinpath(dir, "rt.jld2") && isfile(path)
        sl, il, ol = CMS.dpm_load("rt", dir)
        @test bh_snap(sl) == bh_snap(st)
        @test all(f -> getfield(il.params, f) == getfield(input.params, f), fieldnames(CMS.InputParams))
        @test bh_outsnap(ol) == bh_outsnap(out)
        @test (ol.thin, ol.latent_thin, ol.sweep0) == (out.thin, out.latent_thin, out.sweep0)
        @test bh_snap(CMS.dpm_load_state("rt", dir)) == bh_snap(st)
        ## appending refreshes the saved input as well as the state
        input.params.M = 7
        st, input, out2 = sl_quiet(() -> CMS.dpm!(st, input, CMS.GibbsOut(0); rng=rng))
        CMS.dpm_save(st, input, out2; fname="rt", dir=dir)
        sl, il, outs = CMS.dpm_load("rt", dir)
        @test il.params.M == 7 && sl.state_sampler.batch_m == 12
        @test sort(collect(keys(outs))) == ["out-1:5", "out-6:12"]
    end
end

@testset "save and load: dpm_save checks" begin
    st, input, out, rng = sl_init()
    mktempdir() do dir
        ## nothing to save straight after dpm_init
        @test_throws ArgumentError CMS.dpm_save(st, input, out; fname="e", dir=dir)
        @test occursin("no sweeps", sl_err(() -> CMS.dpm_save(st, input, out; fname="e", dir=dir)))
        @test !isfile(joinpath(dir, "e.jld2"))
        ## dir without a trailing slash writes inside dir
        st, input, out = sl_quiet(() -> CMS.dpm!(st, input, out; rng=rng))
        sub = joinpath(dir, "sub")
        mkdir(sub)
        CMS.dpm_save(st, input, out; fname="x", dir=sub)
        @test isfile(joinpath(sub, "x.jld2")) && !isfile(sub * "x.jld2")
    end
end

@testset "save and load: dpm_dump! batches and dpm_combine_outputs" begin
    ## the same chain in one call, same seed and rng
    ref = begin
        st, input, out, rng = sl_init(; M=15)
        st, input, out = sl_quiet(() -> CMS.dpm!(st, input, out; rng=rng))
        (bh_snap(st), bh_outsnap(out))
    end
    mktempdir() do dir
        st, input, (b1, b2, b3) = sl_batches(dir)
        @test bh_snap(st) == ref[1]
        sl, il, outs = CMS.dpm_load("chain", dir)
        @test outs isa Dict && sort(collect(keys(outs))) == ["out-11:15", "out-1:5", "out-6:10"]  # string order
        @test bh_outsnap(outs["out-1:5"]) == bh_outsnap(b1)
        @test bh_outsnap(outs["out-6:10"]) == bh_outsnap(b2)
        @test bh_outsnap(outs["out-11:15"]) == bh_outsnap(b3)
        before = deepcopy(Dict(k => (bh_outsnap(v), v.sweep0) for (k, v) in outs))
        comb = CMS.dpm_combine_outputs(outs)
        ## sweep order, all seven vectors, sweep0 of the first batch
        @test comb.sweep0 == 0 && comb.thin == 1
        @test all(length(getfield(comb, f)) == 15 for f in (:out_dp, :out_theta, :out_hyper, :out_sep, :out_r))
        @test length(comb.out_data) == 0 && length(comb.out_labels) == 0   # latent_thin = 0
        @test bh_outsnap(comb) == ref[2]
        @test bh_outsnap(comb) == map(vcat, bh_outsnap(b1), bh_outsnap(b2), bh_outsnap(b3))
        ## the input batches are unchanged
        @test Dict(k => (bh_outsnap(v), v.sweep0) for (k, v) in outs) == before
        @test all(length(v.out_dp) == 5 && length(v.out_hyper) == 5 for v in values(outs))
        ## effects on the combined output: no burn-in warning once burn covers the hold and the move
        @test_logs min_level=Base.CoreLogging.Warn effects(comb, il; rng=Xoshiro(1), n_g0=2, burn=4)
        @test_logs (:warn, r"burn = 2") min_level=Base.CoreLogging.Warn effects(comb, il; rng=Xoshiro(1), n_g0=2, burn=2)
        ## one batch: a new GibbsOut, not the batch itself
        one = CMS.dpm_combine_outputs(Dict("out-6:10" => outs["out-6:10"]))
        @test one !== outs["out-6:10"] && one.out_dp !== outs["out-6:10"].out_dp && one.out_r !== outs["out-6:10"].out_r
        @test bh_outsnap(one) == bh_outsnap(b2) && one.sweep0 == 5
        ## a missing first batch is fine: sweep0 follows the first remaining batch
        tail = CMS.dpm_combine_outputs(Dict(k => outs[k] for k in ("out-6:10", "out-11:15")))
        @test tail.sweep0 == 5 && length(tail.out_dp) == 10
    end
end

@testset "save and load: dpm_combine_outputs rejects bad batches" begin
    mktempdir() do dir
        sl_batches(dir)
        _, _, outs = CMS.dpm_load("chain", dir)
        b1, b2, b3 = outs["out-1:5"], outs["out-6:10"], outs["out-11:15"]
        comb12 = CMS.dpm_combine_outputs(Dict("out-1:5" => b1, "out-6:10" => b2))
        cases = [
            ("gap", Dict("out-1:5" => b1, "out-11:15" => b3), "sweeps 6:10 are missing"),
            ("overlap", Dict("out-1:5" => b1, "out-1:10" => comb12), "overlap (a batch saved from an output that dpm! appended to"),
            ("thin", Dict("out-1:5" => b1, "out-6:10" => (x = deepcopy(b2); x.thin = 5; x)), "thin = 5"),
            ("key vs sweep0", Dict("out-1:5" => b1, "out-6:10" => b3), "starts after sweep 10"),
            ("key vs length", Dict("out-1:6" => b1), "not the 6 its key says (the keys assume M is a multiple of thin)"),
            ("bad key", Dict("out-1-5" => b1), "is not of the form"),
            ("empty", Dict(), "no batches"),
        ]
        for (name, d, msg) in cases
            @test_throws ArgumentError CMS.dpm_combine_outputs(d)
            @test occursin(msg, sl_err(() -> CMS.dpm_combine_outputs(d)))
        end
        ## the batches are unchanged by the failed calls
        @test length(b1.out_dp) == 5 && b2.thin == 1
    end
end

@testset "save and load: saving an appended output again overlaps, and the error says why" begin
    st, input, out, rng = sl_init()
    mktempdir() do dir
        st, input, out = sl_quiet(() -> CMS.dpm!(st, input, out; rng=rng))
        CMS.dpm_save(st, input, out; fname="a", dir=dir)
        st, input, out = sl_quiet(() -> CMS.dpm!(st, input, out; rng=rng))     # appends: out holds sweeps 1:10
        CMS.dpm_save(st, input, out; fname="a", dir=dir)
        _, _, outs = CMS.dpm_load("a", dir)
        @test sort(collect(keys(outs))) == ["out-1:10", "out-1:5"]
        msg = sl_err(() -> CMS.dpm_combine_outputs(outs))
        @test occursin("overlap", msg) && occursin("keep only the longer one", msg)
        ## keeping the longer one works
        @test length(CMS.dpm_combine_outputs(Dict("out-1:10" => outs["out-1:10"])).out_dp) == 10
    end
end

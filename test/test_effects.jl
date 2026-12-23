# test/test_effects.jl -- Phase 5: per-draw label-invariant effects and partition summaries
using Test, CausalMixtures, LinearAlgebra, Random, Statistics, Distributions
isdefined(Main, :TestHelpers) || include("TestHelpers.jl")
using .TestHelpers
const CME = CausalMixtures

## a short run of one sampler on hedonic data
function short_run(model, sl; n=120, M=40, latent_thin=1, seed=3, ys=1.0, burnin_hold=:auto)
    data = generate_hedonic_data(n, 7)
    df = copy(data.df); df.Y_obs .*= ys
    raw = CME.RawData(data.formulas.formula_y, data.formulas.formula_d, df)
    p = CME.InputParams(M=M, scale_data=(true, true), verbose=false, model=model, slopes=sl, latent_thin=latent_thin,
                        burnin_hold=burnin_hold)
    rng = Xoshiro(seed)
    pr = setup_default_priors(2, 3; J = model == "gaussian" ? 1 : 10, slopes=sl)
    _, input, out = CME.dpm!(CME.dpm_init(raw, pr, p; rng=rng)...; rng=rng)
    return input, out
end

## effects() as it was before the `target` keyword (commit cba89e9), kept verbatim apart from the
## CME. prefixes and the return value: the reference for target = :conditional
function effects_before_target(out, input; rng, n_g0=20, burn=0, weights=:dirichlet)
    X, W = input.data.X, input.data.W
    kz, kx, n = input.dims.kz, input.dims.kx, input.dims.n
    sy = input.data.y.s[1]
    d = input.data.d
    tr, un = findall(==(1), d), findall(==(0), d)
    ps = input.priors.prior_theta.prior_Sigma
    G0S = CME.NobileFactor(ps.rho .* ps.R)
    D = input.params.model == "marginal" ? CME.DesignA(input) : nothing
    S = length(out.out_dp)
    keep = (burn + 1):S
    CME.warn_burn_adapt(out, input.params, burn)
    pate, patt, patu = zeros(length(keep)), zeros(length(keep)), zeros(length(keep))
    xbar = vec(mean(X, dims=1))
    for (t, s) in enumerate(keep)
        G0s = isassigned(out.out_r, s) && length(out.out_r[s]) == 2 ? CME.NobileFactor(ps.rho .* CME.draw_R(out, input, s)) : G0S
        betas, Sigmas, pis = CME.draw_mixture(rng, out, input, s, D, G0s; n_g0=n_g0, weights=weights)
        pate[t] = sy * sum(pis[j] * dot(xbar, betas[j][kz+1:kz+kx] - betas[j][kz+kx+1:end]) for j in eachindex(pis))
        at, au = 0.0, 0.0
        for i in tr
            at += CME.te_point(betas, Sigmas, pis, view(X, i, :), view(W, i, :), kz, kx)[1]
        end
        for i in un
            au += CME.te_point(betas, Sigmas, pis, view(X, i, :), view(W, i, :), kz, kx)[2]
        end
        patt[t] = sy * at / max(length(tr), 1)
        patu[t] = sy * au / max(length(un), 1)
    end
    satt, satu = Float64[], Float64[]
    if out.latent_thin > 0
        lburn = burn * out.thin ÷ out.latent_thin   # the same share of the run
        for s in (lburn + 1):length(out.out_data)
            isassigned(out.out_data, s) || continue
            z = out.out_data[s]
            push!(satt, sy * mean(z.y1[i] - z.y0[i] for i in tr))
            push!(satu, sy * mean(z.y1[i] - z.y0[i] for i in un))
        end
    end
    return (pate=pate, patt=patt, patu=patu, satt=satt, satu=satu)
end

const EFFECT_FIELDS = (:pate, :patt, :patu, :satt, :satu)
same_effects(a, b) = all(getfield(a, f) == getfield(b, f) for f in EFFECT_FIELDS)

@testset "Effects (Phase 5)" begin

@testset "closed-form TT and TUT = Monte Carlo over the mixture" begin
    rng = test_rng()
    kz, kx = 2, 2
    x, w = [1.0, 0.4], [1.0, -0.3]
    betas = [[0.2, 0.5, 1.0, 2.0, 0.0, 0.5], [-0.6, 1.0, 3.0, 0.5, 1.0, -1.0], [0.9, -0.4, -1.0, 1.0, 0.5, 2.0]]
    Sigmas = [[1.0 0.6 -0.4; 0.6 1.5 0.2; -0.4 0.2 0.8], [1.0 -0.5 0.3; -0.5 1.0 0.1; 0.3 0.1 2.0],
              [1.0 0.2 0.7; 0.2 0.6 0.0; 0.7 0.0 1.2]]
    pis = [0.5, 0.3, 0.2]
    TT, TUT = CME.te_point(betas, Sigmas, pis, x, w, kz, kx)
    N = 2_000_000
    C = Categorical(pis)
    Ls = [cholesky(S).L for S in Sigmas]
    st, nt, su, nu = 0.0, 0, 0.0, 0
    g = zeros(N)
    for r in 1:N
        j = rand(rng, C)
        b = betas[j]
        e = Ls[j] * randn(rng, 3)
        ds = dot(w, b[1:kz]) + e[1]
        gain = dot(x, b[kz+1:kz+kx] - b[kz+kx+1:end]) + e[2] - e[3]
        if ds > 0
            st += gain; nt += 1
        else
            su += gain; nu += 1
        end
        g[r] = gain
    end
    se = std(g) / sqrt(min(nt, nu))
    @test abs(st / nt - TT) < 4.5se
    @test abs(su / nu - TUT) < 4.5se
end

@testset "k = 1 (gaussian): PATE = x'(beta1 - beta0), Heckman TT and TUT" begin
    input, out = short_run("gaussian", :common)
    e = CME.effects(out, input; rng=Xoshiro(1))
    kz, kx = input.dims.kz, input.dims.kx
    X, W, d, sy = input.data.X, input.data.W, input.data.d, input.data.y.s[1]
    s = length(out.out_dp)
    th = out.out_theta[s][1]
    b, S = th.beta, th.Sigma
    Delta(i) = dot(X[i, :], b[kz+1:kz+kx] - b[kz+kx+1:end])
    idx(i) = dot(W[i, :], b[1:kz])
    lam(v) = pdf(Normal(), v) / cdf(Normal(), v)
    c = S[1, 2] - S[1, 3]
    @test e.pate[s] ≈ sy * mean(Delta(i) for i in 1:input.dims.n)
    @test e.patt[s] ≈ sy * mean(Delta(i) + c * lam(idx(i)) for i in findall(==(1), d))
    @test e.patu[s] ≈ sy * mean(Delta(i) - c * pdf(Normal(), idx(i)) / (1 - cdf(Normal(), idx(i))) for i in findall(==(0), d))
end

@testset "label invariance: permuting the clusters changes nothing" begin
    for sl in (:common, :cluster)
        input, out = short_run("marginal", sl; M=30)
        e1 = CME.effects(out, input; rng=Xoshiro(5), weights=:mean)
        out2 = deepcopy(out)
        for s in eachindex(out2.out_dp)
            dp = out2.out_dp[s]
            K = length(dp.njs)
            perm = shuffle(Xoshiro(s), 1:K)
            out2.out_dp[s] = CME.DrawDP(dp.J, dp.njs[perm], dp.ws, dp.alpha, dp.eta)
            out2.out_theta[s] = out2.out_theta[s][perm]
        end
        e2 = CME.effects(out2, input; rng=Xoshiro(5), weights=:mean)
        @test e1.pate ≈ e2.pate && e1.patt ≈ e2.patt && e1.patu ≈ e2.patu
        @test any(s -> length(out.out_dp[s].njs) > 1, eachindex(out.out_dp)) || sl == :cluster
    end
end

@testset "Dirichlet weights use n_j and alpha" begin
    rng = test_rng()
    njs, a = [30, 12, 5], 0.7
    N = 200_000
    P = reduce(hcat, [CME.draw_weights(rng, njs, a) for _ in 1:N])'
    A = vcat(njs, a); A0 = sum(A)
    m = A ./ A0
    v = A .* (A0 .- A) ./ (A0^2 * (A0 + 1))
    @test maximum(abs, (vec(mean(P, dims=1)) - m) ./ sqrt.(v ./ N)) < 4.5
    @test maximum(abs, vec(var(P, dims=1)) ./ v .- 1) < 0.02
    @test CME.draw_weights(rng, njs, a; weights=:mean) ≈ m
end

@testset "effects are on the original y scale" begin
    ## burnin_hold = 0 pinned (Phase 7 stage 6): the two chains differ in the last bits of the
    ## standardized data, and the :auto hold's 300-sweep fit lets that grow past rtol = 1e-6
    i1, o1 = short_run("marginal", :common; M=20, burnin_hold=0)
    i2, o2 = short_run("marginal", :common; M=20, ys=10.0, burnin_hold=0)
    e1 = CME.effects(o1, i1; rng=Xoshiro(2), weights=:mean)
    e2 = CME.effects(o2, i2; rng=Xoshiro(2), weights=:mean)
    @test i2.data.y.s[1] ≈ 10 * i1.data.y.s[1]
    @test e2.pate ≈ 10 .* e1.pate rtol=1e-6
    @test e2.patt ≈ 10 .* e1.patt rtol=1e-6
    @test e2.satt ≈ 10 .* e1.satt rtol=1e-6
end

@testset "per-draw outputs, summary, SATT/SATU and partition summaries" begin
    for (model, sl) in (("marginal", :common), ("gaussian", :common), ("blocked", :cluster), ("dpm", :cluster))
        input, out = short_run(model, sl; M=24, latent_thin=2)
        e = CME.effects(out, input; rng=Xoshiro(1), burn=4)
        @test length(e.pate) == 20 && all(isfinite, e.pate) && all(isfinite, e.patt) && all(isfinite, e.patu)
        @test length(e.satt) == 10      # latent draws every 2nd iteration, after the same burn-in share
        ## SATT recomputed from the saved latent data
        z = out.out_data[end]; d = input.data.d; sy = input.data.y.s[1]
        @test e.satt[end] ≈ sy * mean((z.y1 - z.y0)[d .== 1])
        s1 = CME.effects_summary(e)
        @test s1.pate.q[1] <= s1.pate.q[2] <= s1.pate.q[3] && isnan(s1.pate.rhat)
        s2 = CME.effects_summary([e, e])
        @test s2.pate.mean ≈ s1.pate.mean && isfinite(s2.pate.rhat)
    end
    input, out = short_run("marginal", :common; M=30, latent_thin=1)
    ps = CME.partition_summary(out; burn=10)
    n = input.dims.n
    @test size(ps.psm) == (n, n) && ps.psm == ps.psm' && all(diag(ps.psm) .== 1)
    @test length(ps.point) == n && minimum(ps.point) == 1
    @test sum(values(ps.k)) ≈ 1 && 0 <= ps.separated <= 1
    ## the point partition has the smallest expected Binder loss among the saved ones
    L(c) = sum(abs((c[i] == c[j]) - ps.psm[i, j]) for j in 2:n for i in 1:(j - 1))
    @test ps.binder ≈ L(ps.point)
    @test all(L(out.out_labels[s]) >= ps.binder - 1e-9 for s in 11:30)
    @test_throws ArgumentError CME.partition_summary(short_run("marginal", :common; M=5, latent_thin=0)[2])
end

@testset "target = :conditional is the old effects(), bit for bit" begin
    for (model, sl) in (("marginal", :common), ("gaussian", :common), ("blocked", :cluster), ("dpm", :cluster), ("fmn", :cluster))
        input, out = short_run(model, sl; M=20, latent_thin=2)
        for kw in ((;), (burn=4, n_g0=3), (weights=:mean, n_g0=0))
            r0, r1, r2 = Xoshiro(9), Xoshiro(9), Xoshiro(9)
            e0 = effects_before_target(out, input; rng=r0, kw...)
            e1 = CME.effects(out, input; rng=r1, kw...)
            e2 = CME.effects(out, input; rng=r2, target=:conditional, kw...)
            @test same_effects(e0, e1) && same_effects(e0, e2)
            @test e1.target == e2.target == :conditional
            @test r0 == r1 == r2
        end
    end
end

@testset "target = :population: moments with the parameters held fixed" begin
    ## the last gaussian draw repeated T times: no mixture noise, so only the unit weights vary
    T = 100_000
    input, out = short_run("gaussian", :common; M=10, latent_thin=0, ys=5.0)
    input.params.collapsed_move = :none   # no burn-in warning
    th, dp = out.out_theta[end], out.out_dp[end]
    out.out_theta, out.out_dp, out.out_r = fill(th, T), fill(dp, T), Vector{Vector{Float64}}(undef, T)
    c = CME.effects(out, input; rng=Xoshiro(1))
    e = CME.effects(out, input; rng=Xoshiro(1), target=:population)
    @test e.target == :population
    sy = input.data.y.s[1]
    @test abs(sy - 1) > 0.1
    X, W, d, n = input.data.X, input.data.W, input.data.d, input.dims.n
    kz, kx = input.dims.kz, input.dims.kx
    b, S = th[1].beta, th[1].Sigma
    Delta = sy .* (X * (b[kz+1:kz+kx] - b[kz+kx+1:end]))
    te = [CME.te_point([b], [S], [1.0], X[i, :], W[i, :], kz, kx) for i in 1:n]
    tr, un = findall(==(1), d), findall(==(0), d)
    TT, TUT = sy .* first.(te[tr]), sy .* last.(te[un])
    pvar(x) = mean((x .- mean(x)) .^ 2)
    pcov(x, y) = mean((x .- mean(x)) .* (y .- mean(y)))
    ## tolerance 4 Monte Carlo standard errors, T = 100,000 draws
    near(x, target) = abs(mean(x) - target) < 4 * std(x) / sqrt(T)
    for (f, v) in ((:pate, Delta), (:patt, TT), (:patu, TUT))
        x = getfield(e, f)
        @test all(getfield(c, f) .≈ mean(v))
        @test near(x, mean(v))
        @test near((x .- mean(v)) .^ 2, pvar(v) / (length(v) + 1))
    end
    ## the covariances fail if the estimands use separate weights (they would be 0)
    for (x, g, v) in ((e.patt, tr, TT), (e.patu, un, TUT))
        m = length(g)
        @test near((e.pate .- mean(Delta)) .* (x .- mean(v)), m / n * pcov(Delta[g], v) / (m + 1))
    end
end

@testset "target = :population: the mean over several components" begin
    ## one fmn draw with several occupied components repeated T times: its weights n_j / n are fixed
    T = 20_000
    input, out = short_run("fmn", :cluster; M=20, latent_thin=0, ys=5.0)
    s = findlast(dp -> count(>(0), dp.njs) > 1, out.out_dp)
    @test s !== nothing
    out.out_theta, out.out_dp, out.out_r = fill(out.out_theta[s], T), fill(out.out_dp[s], T), Vector{Vector{Float64}}(undef, T)
    both = CME.effects_targets(out, input; rng=Xoshiro(1))
    for f in (:pate, :patt, :patu)
        x = getfield(both.population, f)
        @test abs(mean(x) - getfield(both.conditional, f)[1]) < 4 * std(x) / sqrt(T)
    end
end

@testset "target = :population advances rng: the next call has other weights" begin
    input, out = short_run("gaussian", :common; M=20)
    rng = Xoshiro(4)
    e1 = CME.effects(out, input; rng=rng, target=:population)
    e2 = CME.effects(out, input; rng=rng, target=:population)
    @test all(getfield(e1, f) != getfield(e2, f) for f in (:pate, :patt, :patu))
    seed_global!()
    g1 = CME.effects(out, input; target=:population)
    g2 = CME.effects(out, input; target=:population)
    @test all(getfield(g1, f) != getfield(g2, f) for f in (:pate, :patt, :patu))
end

@testset "both targets: same mixture draws, same SATT and SATU, one pass = two calls" begin
    for (model, sl) in (("marginal", :common), ("gaussian", :common))
        input, out = short_run(model, sl; M=30)
        r1, r2, r3 = Xoshiro(6), Xoshiro(6), Xoshiro(6)
        c = CME.effects(out, input; rng=r1, burn=5)
        p = CME.effects(out, input; rng=r2, burn=5, target=:population)
        both = CME.effects_targets(out, input; rng=r3, burn=5)
        @test same_effects(both.conditional, c) && both.conditional.target == :conditional
        @test same_effects(both.population, p) && both.population.target == :population
        @test p.satt == c.satt && p.satu == c.satu && !isempty(p.satt)
        @test length(p.pate) == 25 && all(x -> all(isfinite, x), (p.pate, p.patt, p.patu))
        @test all(getfield(p, f) != getfield(c, f) for f in (:pate, :patt, :patu))
        ## the mixture draws took the same numbers from rng; :population then takes one more
        rand(r1, UInt64)
        @test r1 == r2 == r3
    end
end

@testset "targets: empty groups, errors, the five-argument constructor" begin
    input, out = short_run("gaussian", :common; M=10, latent_thin=0)
    for dval in (0, 1)
        input.data.d .= dval
        both = CME.effects_targets(out, input; rng=Xoshiro(1))
        for e in both
            empty, full = dval == 0 ? (e.patt, e.patu) : (e.patu, e.patt)
            @test all(==(0), empty) && all(isfinite, full) && all(!=(0), full)
        end
    end
    @test_throws ArgumentError CME.effects(out, input; target=:sample)
    v = collect(1.0:10.0)
    e5 = CME.Effects(v, v, v, Float64[], Float64[])
    @test e5.target == :conditional
    p = CME.Effects(v, v, v, Float64[], Float64[], :population)
    @test_throws ArgumentError CME.effects_summary([e5, p])
    @test CME.effects_summary([p, p]).pate.mean == CME.effects_summary([e5, e5]).pate.mean
end

end # Phase 5

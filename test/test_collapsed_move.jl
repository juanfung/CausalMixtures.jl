# test/test_collapsed_move.jl -- Phase 4g, option D: the collapsed observed-data move of
# (intercepts, delta) | Omega with the latent data integrated out, then the joint latent redraw
using Test, CausalMixtures, LinearAlgebra, Random, Statistics, Distributions
isdefined(Main, :TestHelpers) || include("TestHelpers.jl")
using .TestHelpers
const CMC = CausalMixtures

## a sampler state for generate_hedonic_data(n, seed)
function cm_setup(model, slopes, mv; n=40, seed=3, hier=true, J=3, adapt=0, steps=1, priors=nothing, raw=nothing)
    if raw === nothing
        data = generate_hedonic_data(n, seed)
        raw = CMC.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
    end
    p = CMC.InputParams(M=1, scale_data=(true, true), verbose=false, model=model, slopes=slopes,
                        hierarchical = model == "marginal" && hier, collapsed_move=mv, collapsed_adapt=adapt,
                        collapsed_steps=steps)
    pr = priors === nothing ? setup_default_priors(raw; J = model == "gaussian" ? 1 : J,
                                                   slopes = model == "marginal" ? slopes : :cluster) : priors
    st, input, _ = CMC.dpm_init(raw, pr, p; rng=Xoshiro(seed))
    return st, input
end

## a random cluster 1 (beta, Sigma) and, with hier, random (m, tau2); returns D (or nothing)
function cm_randomize!(rng, st, input)
    ps = input.priors.prior_theta.prior_Sigma
    th = st.state_theta[1]
    S = CMC.NobileWishart(rng, ps.rho, ps.rho .* CMC.sigma_R(st, input))
    st.state_theta[1] = CMC.Theta(beta=th.beta .+ 0.3 .* randn(rng, length(th.beta)), Sigma=S)
    input.params.model == "gaussian" && return nothing
    D = DesignA(input)
    if D.hier
        st.state_hyper.m = 0.5 .* randn(rng, 3)
        st.state_hyper.tau2 = 0.2 .+ rand(rng, 3)
    end
    CMC.sync_hyper!(st, D)
    ## the shared slopes of cluster 1 in every cluster (Design A keeps one b)
    b = st.state_theta[1].beta[D.gidx]
    for j in eachindex(st.state_theta)
        st.state_theta[j] = CMC.Theta(beta=CMC.full_beta(D, st.state_theta[j].beta[D.cidx], b), Sigma=st.state_theta[j].Sigma)
    end
    return D
end

## the current rp of the state
cm_rp(st, input) = CMC.RidgePrior(CMC.PriorSigma(input.priors.prior_theta.prior_Sigma.rho, CMC.sigma_R(st, input)))

@testset "Collapsed observed-data move (Phase 4g)" begin

@testset "target = prior x observed-data likelihood: $model $slopes $mv hier=$hier corr=$corr" for (model, slopes, mv, hier, corr) in (
        ("marginal", :common, :outcome, true, false), ("marginal", :common, :all, false, false),
        ("marginal", :common, :all, true, false), ("marginal", :cluster, :outcome, true, false),
        ("marginal", :cluster, :all, false, false), ("marginal", :cluster, :all, false, true),
        ("gaussian", :cluster, :outcome, false, false), ("gaussian", :cluster, :all, false, false),
        ("gaussian", :cluster, :all, false, true), ("gaussian", :cluster, :outcome, false, true))
    rng = test_rng()
    pri = nothing
    if corr   # a correlated coefficient prior: the general Gaussian conditional of the intercepts
        data = generate_hedonic_data(40, 3)
        raw = CMC.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
        pr = setup_default_priors(raw; J = model == "gaussian" ? 1 : 3, slopes=:cluster)
        q = length(pr.prior_theta.prior_beta.mu)
        A = 0.3 .* randn(rng, q, q)
        Vc = Matrix(inv(pr.prior_theta.prior_beta.V)) + A * A'
        pri = CMC.InputPriors(pr.prior_dp, CMC.PriorTheta(CMC.PriorBeta(randn(rng, q) .* 0.2, Vc, false), pr.prior_theta.prior_Sigma), :cluster)
    end
    st, input = cm_setup(model, slopes, mv; hier=hier, priors=pri)
    D = cm_randomize!(rng, st, input)
    rp = cm_rp(st, input)
    b = CMC.collapsed_block(st, input, 1, D, rp)
    X, W, y, d = input.data.X, input.data.W, input.data.y.a, input.data.d
    idx = model == "gaussian" ? (1:input.dims.n) : st.state_dp.members[1]
    @test b.idx == collect(idx)
    ## positions: the block's intercepts in the full beta
    ipos = CMC.collapsed_intercepts(input)
    @test b.pos == ipos[mv == :all ? (1:3) : (2:3)]
    ## the independent target: the JOINT prior of the cluster coefficients (so differences over the
    ## block equal those of the conditional), the delta | Omega prior, and obs_loglik
    pb = input.priors.prior_theta.prior_beta
    if model == "gaussian"
        cpos, mu0, V0 = collect(1:length(pb.mu)), pb.mu, pb.Vcov
    else
        cpos = D.cidx
        mu0, V0 = pb.mu[cpos], Matrix(pb.Vcov[cpos, cpos])
        if hier
            for (a, l) in enumerate(D.icidx)
                mu0[l] = st.state_hyper.m[a]
                V0[l, :] .= 0; V0[:, l] .= 0; V0[l, l] = st.state_hyper.tau2[a]
            end
        end
    end
    _, O = CMC.sigma_delta_omega(st.state_theta[1].Sigma)
    function indep(t)
        beta = copy(st.state_theta[1].beta)
        ni = length(b.pos)
        beta[b.pos] = t[1:ni]
        dl = t[ni+1:end]
        S = CMC.sigma_from_delta_omega(dl, O)
        return logpdf(MvNormal(mu0, Symmetric(V0)), beta[cpos]) + logpdf(MvNormal(rp.c, Symmetric(O ./ rp.Psi11)), dl) +
               CMC.obs_loglik(beta, S, X, W, y, d, idx)
    end
    t0 = CMC.collapsed_theta(b)
    @test t0[1:end-2] == st.state_theta[1].beta[b.pos]
    @test t0[end-1:end] == [st.state_theta[1].Sigma[1, 2], st.state_theta[1].Sigma[1, 3]]
    ts = [t0 .+ 0.3 .* randn(rng, length(t0)) for _ in 1:6]
    a = [CMC.collapsed_logtarget(b, t, input) for t in ts]
    c = [indep(t) for t in ts]
    @test (a .- a[1]) ≈ (c .- c[1]) atol=1e-8
    ## the move's Sigma keeps Omega and sigma11 = 1
    S1 = CMC.collapsed_sigma(b, ts[2])
    @test S1[1, 1] == 1 && CMC.sigma_delta_omega(S1)[2] ≈ O
end

@testset "[VERIFY a] delta | Omega prior = the NobileWishart density along delta, Omega fixed ($nm)" for (nm, rho, Psi) in (
        ("C3", 10, 10 .* Matrix(Diagonal([0.1, 0.153, 0.153]))), ("general Psi", 9, [5.0 1 -1; 1 4 0.5; -1 0.5 3]))
    rng = test_rng()
    rp = CMC.RidgePrior(CMC.PriorSigma(rho, Psi ./ rho))
    lnobile(S) = -(rho + 4) / 2 * logdet(S) - tr(Psi * inv(S)) / 2
    for _ in 1:5
        _, O = CMC.sigma_delta_omega(CMC.NobileWishart(rng, rho, Psi))
        ds = [randn(rng, 2) .* 0.5 for _ in 1:6]
        a = [lnobile(CMC.sigma_from_delta_omega(dl, O)) for dl in ds]
        c = [logpdf(MvNormal(rp.c, Symmetric(O ./ rp.Psi11)), dl) for dl in ds]
        @test (a .- a[1]) ≈ (c .- c[1]) atol=1e-8
    end
end

@testset "[VERIFY b] obs_loglik on the full beta = the R2 score with the global shift (:common)" begin
    rng = test_rng()
    st, input = cm_setup("marginal", :common, :outcome)
    D = cm_randomize!(rng, st, input)
    th = st.state_theta[1]
    b = th.beta[D.gidx]
    @test !isempty(b) && any(!=(0), b)
    X, W, y, d = input.data.X, input.data.W, input.data.y.a, input.data.d
    for i in 1:input.dims.n
        g = CMC.unit_mean(D.Xg, D.Wg, b, i)
        mu = CMC.unit_mean(D.Xc, D.Wc, th.beta[D.cidx], i)
        yo = y[i] - (d[i] == 1 ? g[2] : g[3])
        @test CMC.obs_loglik(th.beta, th.Sigma, X, W, y, d, [i]) ≈ CMC.r2_score(mu, th.Sigma, yo, d[i], g[1]) atol=1e-10
    end
end

@testset "[VERIFY c] joint latent redraw = brute-force conditional of N3 (d = $d)" for d in (1, 0)
    rng = test_rng()
    mu = (0.3, 1.0, -0.5)
    S = [1.0 0.6 -0.5; 0.6 1.5 0.4; -0.5 0.4 1.2]
    o, m = d == 1 ? (2, 3) : (3, 2)
    yo = 1.2
    N = 200_000
    A = Matrix{Float64}(undef, N, 2)
    for t in 1:N
        z = CMC.r2_draw(rng, mu, S, yo, d, 0.0)
        A[t, 1], A[t, 2] = z[1], z[m]
        t == 1 && @test z[o] == yo
    end
    @test all(d == 1 ? A[:, 1] .> 0 : A[:, 1] .< 0)
    ## brute force: z ~ N3(mu, S), keep the sign of d* given by d and y_o within +-eps of yo
    L = cholesky(S).L
    eps = 0.01
    Bs = Matrix{Float64}[]
    while sum(size.(Bs, 1); init=0) < 40_000
        Z = collect(mu) .+ L * randn(rng, 3, 1_000_000)
        keep = findall(t -> (Z[1, t] > 0) == (d == 1) && abs(Z[o, t] - yo) < eps, axes(Z, 2))
        push!(Bs, Matrix(Z[[1, m], keep]'))
    end
    Bm = reduce(vcat, Bs)
    sq(X) = (X .- mean(X, dims=1)) .^ 2
    @test maximum(abs, two_sample_zscores(A, Bm)) < 4.5
    @test maximum(abs, two_sample_zscores(sq(A), sq(Bm))) < 4.5
    @test abs(two_sample_zscores(A[:, 1] .* A[:, 2], Bm[:, 1] .* Bm[:, 2])[1]) < 4.5
    ## power: y_miss drawn given d* = 0 (the old d*) is detected
    Aw = copy(A); Aw[:, 2] .= [CMC.r2_draw(rng, mu, S, yo, d, 0.0)[m] for _ in 1:N]   # independent of A's d*
    @test abs(two_sample_zscores(Aw[:, 1] .* Aw[:, 2], Bm[:, 1] .* Bm[:, 2])[1]) > 6
end

@testset "the move's redraw keeps the data: treated d* > 0, controls d* < 0, y_obs unchanged ($model)" for model in ("marginal", "gaussian")
    rng = test_rng()
    st, input = cm_setup(model, :common, :all)
    D = model == "marginal" ? DesignA(input) : nothing
    y, d = input.data.y.a, input.data.d
    for _ in 1:3
        CMC.collapsed_move!(rng, st, input, D)
        sd = st.state_data
        @test all(i -> d[i] == 1 ? sd.dstar[i] > 0 && sd.y1[i] == y[i] : sd.dstar[i] < 0 && sd.y0[i] == y[i], 1:input.dims.n)
    end
end

## invariance of the move alone (fixed proposal) against importance sampling of its target
@testset "invariance of the move alone (fixed proposal) vs importance sampling: $model $mv" for (model, mv) in (
        ("gaussian", :all), ("gaussian", :outcome), ("marginal", :outcome), ("marginal", :all))
    rng = test_rng()
    st, input = cm_setup(model, :common, mv; n=12, J=1, seed=5)
    D = cm_randomize!(rng, st, input)
    st.state_dp.J == 1 || error("one cluster expected")
    rp = cm_rp(st, input)
    b = CMC.collapsed_block(st, input, 1, D, rp)
    k = length(CMC.collapsed_theta(b))
    ca = CMC.CollapsedAdapt(k; lambda=1.6)
    st.state_sampler.collapsed = ca
    N = 200_000
    T = Matrix{Float64}(undef, N, k)
    for t in 1:N
        CMC.collapsed_move!(rng, st, input, D)       # sweep = 0: fixed proposal
        th = st.state_theta[1]
        T[t, :] = vcat(th.beta[b.pos], th.Sigma[1, 2], th.Sigma[1, 3])
    end
    acc = collapsed_acceptance(st)
    @test 0.05 < acc.rate < 0.95 && acc.prop == N && acc.lambda == 1.6 && acc.Cinv == Matrix(1.0I, k, k)
    ## Omega and the slopes did not move
    @test CMC.sigma_delta_omega(st.state_theta[1].Sigma)[2] ≈ b.O
    other = setdiff(eachindex(b.beta), b.pos)
    @test st.state_theta[1].beta[other] == b.beta[other]
    ## importance sampling of the target prior x likelihood (the prior written with Distributions)
    ## from a multivariate t_5 proposal; self-normalized, so the proposal (here centred on the
    ## chain's moments) only affects the variance
    pI = MvNormal(b.mI, Symmetric(inv(b.PI)))
    pD = MvNormal(b.c, Symmetric(b.O ./ b.Psi11))
    ni = length(b.pos)
    q = MvTDist(5.0, vec(mean(T, dims=1)), Matrix(Symmetric(1.5 .* cov(T))))
    NI = 200_000
    P = Matrix{Float64}(undef, NI, k)
    lw = Vector{Float64}(undef, NI)
    for t in 1:NI
        x = rand(rng, q)
        P[t, :] = x
        lw[t] = logpdf(pI, x[1:ni]) + logpdf(pD, x[ni+1:end]) + CMC.collapsed_loglik(b, x, input) - logpdf(q, x)
    end
    w = exp.(lw .- maximum(lw)); w ./= sum(w)
    ess_is = 1 / sum(abs2, w)
    @test ess_is > 50_000
    for f in (identity, abs2)
        X = f.(T); Y = f.(P)
        for a in 1:k
            mc, mi = mean(X[:, a]), sum(w .* Y[:, a])
            vi = sum(w .* (Y[:, a] .- mi) .^ 2)
            se = sqrt(var(X[:, a]) / ess_batch(X[:, a]) + vi / ess_is)
            @test abs(mc - mi) / se < 4.5 || (f, a, mc, mi, se)
        end
    end
end

@testset "wiring: defaults and validation" begin
    p = CMC.InputParams()                                                 # model = "marginal"
    @test p.collapsed_move == :all && p.collapsed_steps == 1 && p.collapsed_adapt == 1000
    ## :all is the default for marginal (Phase 6e) and gaussian (Phase 6f), :none for the others
    @test CMC.InputParams(model="marginal").collapsed_move == :all
    @test CMC.InputParams(model="gaussian").collapsed_move == :all
    for model in ("dpm", "blocked", "fmn")
        @test CMC.InputParams(model=model).collapsed_move == :none
    end
    @test CMC.InputParams(model="marginal", collapsed_move=:none).collapsed_move == :none
    @test CMC.InputParams(model="gaussian", collapsed_move=:none).collapsed_move == :none
    @test_throws ArgumentError CMC.InputParams(collapsed_move=:nope)
    @test_throws ArgumentError CMC.InputParams(collapsed_steps=0)
    @test_throws ArgumentError CMC.InputParams(collapsed_adapt=-1)
    ## the positional form before Phase 4g still works, with the move off
    q = CMC.InputParams(10, (true, true), false, "marginal", 1, 0, :common, :r2, false, true, false, :hier, 2.0, 2 / 0.153)
    @test q.collapsed_move == :none && q.M == 10
    @test CMC.InputParams(5, (false, false), false).collapsed_move == :none
    @test size(CMC.StateSampler().collapsed.Cinv) == (0, 0)
    ## other samplers throw
    data = generate_hedonic_data(30, 1)
    raw = CMC.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
    for model in ("dpm", "blocked", "fmn")
        p = CMC.InputParams(M=1, scale_data=(false, false), verbose=false, model=model, collapsed_move=:outcome)
        @test_throws ArgumentError CMC.dpm_init(raw, setup_default_priors(raw; slopes=:cluster), p)
    end
    ## no intercept column: throws when the move is on, fine when off
    raw0 = CMC.RawData(CMC.StatsModels.@formula(Y_obs ~ 0 + X), data.formulas.formula_d, data.df)
    pr0 = setup_default_priors(raw0; slopes=:cluster)
    p0 = CMC.InputParams(M=1, scale_data=(false, false), verbose=false, model="marginal", slopes=:cluster, hierarchical=false, collapsed_move=:outcome)
    @test_throws ArgumentError CMC.dpm_init(raw0, pr0, p0)
    p0.collapsed_move = :none
    @test CMC.dpm_init(raw0, pr0, p0) isa Tuple
    ## with the marginal default (Phase 6e) the message names the default and the way out
    p0 = CMC.InputParams(M=1, scale_data=(false, false), verbose=false, model="marginal", slopes=:cluster, hierarchical=false)
    err = try CMC.dpm_init(raw0, pr0, p0); nothing catch e; e end
    @test err isa ArgumentError && occursin("default for model = \"marginal\"", err.msg) &&
          occursin("collapsed_move = :none", err.msg) && occursin("intercept", err.msg)
    p0 = CMC.InputParams(M=1, scale_data=(false, false), verbose=false, model="marginal", slopes=:cluster, hierarchical=false, collapsed_move=:none)
    @test CMC.dpm_init(raw0, pr0, p0) isa Tuple
    ## the same for the gaussian default (Phase 6f): formulas without an intercept, which the
    ## gaussian sampler ran before 6f, now error at dpm_init unless the move is turned off
    pr0g = setup_default_priors(raw0; J=1)
    p0 = CMC.InputParams(M=1, scale_data=(false, false), verbose=false, model="gaussian")
    err = try CMC.dpm_init(raw0, pr0g, p0); nothing catch e; e end
    @test err isa ArgumentError && occursin("default for model = \"gaussian\" since Phase 6f", err.msg) &&
          occursin("collapsed_move = :none", err.msg) && occursin("intercept", err.msg)
    ## no intercept in the selection formula only: the same error
    raw0z = CMC.RawData(data.formulas.formula_y, CMC.StatsModels.@formula(D_obs ~ 0 + X + Z), data.df)
    err = try CMC.dpm_init(raw0z, setup_default_priors(raw0z; J=1), p0); nothing catch e; e end
    @test err isa ArgumentError && occursin("default for model = \"gaussian\"", err.msg)
    ## an explicit :outcome is not called the default
    err = try CMC.dpm_init(raw0, pr0g, CMC.InputParams(M=1, scale_data=(false, false), verbose=false, model="gaussian", collapsed_move=:outcome)); nothing catch e; e end
    @test err isa ArgumentError && !occursin("default", err.msg) && occursin("collapsed_move = :none", err.msg)
    p0 = CMC.InputParams(M=1, scale_data=(false, false), verbose=false, model="gaussian", collapsed_move=:none)
    @test CMC.dpm_init(raw0, pr0g, p0) isa Tuple
    @test CMC.dpm!(CMC.dpm_init(raw0, pr0g, p0)...) isa Tuple
    ## a state built for the move gets a k x k identity proposal
    st, _ = cm_setup("marginal", :common, :all)
    @test st.state_sampler.collapsed.Cinv == Matrix(1.0I, 5, 5) && st.state_sampler.collapsed.lambda == 1.0
    st, _ = cm_setup("gaussian", :cluster, :outcome)
    @test st.state_sampler.collapsed.Cinv == Matrix(1.0I, 4, 4)
end

@testset "marginal without an intercept: one message names every setting that needs one" begin
    data = generate_hedonic_data(30, 1)
    ## no intercept in the outcome formula, then none in the selection formula
    for raw0 in (CMC.RawData(CMC.StatsModels.@formula(Y_obs ~ 0 + X), data.formulas.formula_d, data.df),
                 CMC.RawData(data.formulas.formula_y, CMC.StatsModels.@formula(D_obs ~ 0 + X + Z), data.df))
        pr0 = setup_default_priors(raw0; slopes=:cluster)
        for mv in (:all, :outcome, :none), slopes in (:common, :cluster), hier in (true, false)
            p = CMC.InputParams(M=1, scale_data=(true, true), verbose=false, model="marginal", collapsed_move=mv,
                                slopes=slopes, hierarchical=hier)
            want = String[]
            mv == :all && push!(want, "collapsed_move = :all (the default for model = \"marginal\" since Phase 6e)")
            mv == :outcome && push!(want, "collapsed_move = :outcome")
            slopes == :common && push!(want, "slopes = :common")
            hier && push!(want, "hierarchical = true")
            if isempty(want)
                @test CMC.dpm_init(raw0, pr0, p) isa Tuple                        # all three set: runs
                @test CMC.dpm!(CMC.dpm_init(raw0, pr0, p)...) isa Tuple
            else
                err = try CMC.dpm_init(raw0, pr0, p); nothing catch e; e end
                @test err isa ArgumentError
                @test startswith(err.msg, "Without an intercept in both formulas, model = \"marginal\" needs " *
                                          "collapsed_move = :none, slopes = :cluster and hierarchical = false (now: ")
                @test err.msg == "Without an intercept in both formulas, model = \"marginal\" needs collapsed_move = :none, " *
                                 "slopes = :cluster and hierarchical = false (now: $(join(want, ", ")))."
            end
        end
    end
end

@testset "wiring: the move off changes nothing; its settings are ignored when off ($model)" for model in ("marginal", "gaussian")
    data = generate_hedonic_data(60, 2)
    raw = CMC.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
    pr = setup_default_priors(raw; J = model == "gaussian" ? 1 : 5)
    runs = map(((1, 1000), (4, 7))) do (s, a)
        p = CMC.InputParams(M=20, scale_data=(true, true), verbose=false, model=model, collapsed_steps=s, collapsed_adapt=a,
                            collapsed_move=:none)   # explicit: the marginal default is :all since Phase 6e
        rng = Xoshiro(11)
        st, _, out = CMC.dpm!(CMC.dpm_init(raw, pr, p; rng=rng)...; rng=rng)
        (st, out)
    end
    @test [t.beta for t in runs[1][2].out_theta[end]] == [t.beta for t in runs[2][2].out_theta[end]]
    @test runs[1][1].state_data.dstar == runs[2][1].state_data.dstar
    @test runs[1][1].state_sampler.collapsed.prop == 0
end

@testset "wiring: the step runs in both rotations, once per cluster per step ($model, latent_first = $lf)" for model in ("marginal", "gaussian"), lf in (false, true)
    rng = test_rng()
    st, input = cm_setup(model, :common, :outcome; steps=3)
    D = model == "marginal" ? DesignA(input) : nothing
    for _ in 1:4
        p0 = st.state_sampler.collapsed.prop
        if model == "marginal"
            CMC.marginal_sweep!(rng, st, input, D; latent_first=lf)
        else
            CMC.update_gaussian_params!(rng, st, input; latent_first=lf)
        end
        @test st.state_sampler.collapsed.prop - p0 == 3 * st.state_dp.J
    end
    ## test mode (latent data fixed) skips the move
    if model == "marginal"
        p0 = st.state_sampler.collapsed.prop
        CMC.marginal_sweep!(rng, st, input, D; test=true)
        @test st.state_sampler.collapsed.prop == p0
    end
end

@testset "wiring: adaptation over dpm! calls, then frozen; a continued chain keeps it ($model)" for model in ("marginal", "gaussian")
    data = generate_hedonic_data(150, 4)
    raw = CMC.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
    pr = setup_default_priors(raw; J = model == "gaussian" ? 1 : 3)
    p = CMC.InputParams(M=30, scale_data=(true, true), verbose=false, model=model, collapsed_move=:all, collapsed_adapt=50)
    rng = Xoshiro(7)
    st, input, out = CMC.dpm_init(raw, pr, p; rng=rng)
    st, input, out = CMC.dpm!(st, input, out; rng=rng)          # sweeps 1-30: adapting
    a1 = collapsed_acceptance(st)
    @test a1.lambda != 1.0 && a1.nhess > 0 && a1.Cinv != Matrix(1.0I, 5, 5) && isposdef(Symmetric(a1.Cinv))
    @test a1.prop == 0 && isnan(a1.rate)
    st, input, out = CMC.dpm!(st, input, out; rng=rng)          # sweeps 31-60: adapting to 50, then frozen
    a2 = collapsed_acceptance(st)
    @test a2.lambda != a1.lambda && a2.nhess >= a1.nhess
    @test a2.prop > 0                                            # sweeps 51-60
    @test length(out.out_dp) == 60
    input.params.M = 20
    st, input, out = CMC.dpm!(st, input, out; rng=rng)          # sweeps 61-80: frozen
    a3 = collapsed_acceptance(st)
    @test a3.lambda == a2.lambda && a3.Cinv == a2.Cinv && a3.nhess == a2.nhess && a3.rate_adapt == a2.rate_adapt
    @test a3.prop > a2.prop && 0 < a3.rate < 1
    @test st.state_sampler.batch_m == 80
end

## the warnings of the move's adaptive sweeps (Phase 6e); messages matched on their key phrases
## (the warning messages, the value) of f()
function warn_logs(f)
    logs, v = Test.collect_test_logs(f; min_level=Base.CoreLogging.Warn)
    return [string(l.message) for l in logs], v
end
adapt_logs(f) = first(warn_logs(f))
n_dpm_warn(logs) = count(m -> occursin("adaptive sweeps, which are not draws", m), logs)
n_eff_warn(logs) = count(m -> occursin("effects: collapsed_move", m), logs)

@testset "Phase 6e: the marginal default runs the move; adaptation warnings" begin
    data = generate_hedonic_data(150, 4)
    raw = CMC.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
    pr = setup_default_priors(raw; J=3)
    ## defaults (collapsed_move = :all) with a short adaptation. burnin_hold = 0 is pinned in this
    ## testset (Phase 7 stage 6): it checks the move's own warnings at collapsed_adapt = 20, which the
    ## :auto default's 500-sweep hold would supersede (test/test_burnin_hold.jl checks those)
    p = CMC.InputParams(M=30, scale_data=(true, true), verbose=false, model="marginal", collapsed_adapt=20, burnin_hold=0)
    @test p.collapsed_move == :all
    rng = Xoshiro(8)
    st, input, out = CMC.dpm_init(raw, pr, p; rng=rng)
    logs, (st, input, out) = warn_logs(() -> CMC.dpm!(st, input, out; rng=rng))
    a = collapsed_acceptance(st)
    @test a.prop > 0 && a.nhess > 0 && 0 <= a.rate <= 1          # sweeps 21-30 after adaptation
    @test out.sweep0 == 0 && length(out.out_dp) == 30
    @test n_dpm_warn(logs) == 0                                  # 30 > collapsed_adapt sweeps
    ## (b) effects: the first kept draw, burn + 1, is sweep burn + 1; adaptive up to sweep 20
    for (burn, w) in ((0, 1), (19, 1), (20, 0), (25, 0))
        @test n_eff_warn(adapt_logs(() -> CMC.effects(out, input; rng=Xoshiro(1), burn=burn, n_g0=0))) == w
    end
    ## continuing into the same output keeps its start (sweep0 = 0)
    input.params.M = 10
    st, input, out = CMC.dpm!(st, input, out; rng=rng)
    @test out.sweep0 == 0 && length(out.out_dp) == 40
    @test n_eff_warn(adapt_logs(() -> CMC.effects(out, input; rng=Xoshiro(1), burn=5, n_g0=0))) == 1
    ## the continuation pattern with a fresh output: its draws start after sweep 40, all post-adaptation
    out2 = CMC.GibbsOut(0)
    logs = adapt_logs(() -> CMC.dpm!(st, input, out2; rng=rng))
    @test out2.sweep0 == 40 && length(out2.out_dp) == 10 && n_dpm_warn(logs) == 0
    @test n_eff_warn(adapt_logs(() -> CMC.effects(out2, input; rng=Xoshiro(1), burn=0, n_g0=0))) == 0

    ## (a) dpm!: warns while the chain has run <= collapsed_adapt sweeps, also with verbose = false
    p = CMC.InputParams(M=10, scale_data=(true, true), verbose=false, model="marginal", collapsed_adapt=20, burnin_hold=0)
    rng = Xoshiro(9)
    st, input, out = CMC.dpm_init(raw, pr, p; rng=rng)
    logs = adapt_logs(() -> CMC.dpm!(st, input, out; rng=rng))     # sweeps 1-10
    @test n_dpm_warn(logs) == 1
    out3 = CMC.GibbsOut(0)
    logs = adapt_logs(() -> CMC.dpm!(st, input, out3; rng=rng))    # sweeps 11-20: still adapting
    @test n_dpm_warn(logs) == 1 && out3.sweep0 == 10
    ## (b) with sweep0 = 10: draw s is sweep 10 + s, adaptive up to s = 10
    @test n_eff_warn(adapt_logs(() -> CMC.effects(out3, input; rng=Xoshiro(1), burn=9, n_g0=0))) == 1
    @test n_eff_warn(adapt_logs(() -> CMC.effects(out3, input; rng=Xoshiro(1), burn=10, n_g0=0))) == 0
    logs = adapt_logs(() -> CMC.dpm!(st, input, CMC.GibbsOut(0); rng=rng))   # sweeps 21-30
    @test n_dpm_warn(logs) == 0
    ## test mode skips the move: no warning (a) there, though the chain is still adapting
    st, input, out = CMC.dpm_init(raw, pr, p; rng=Xoshiro(12))
    @test n_dpm_warn(adapt_logs(() -> CMC.dpm!(st, input, out; test=true, rng=Xoshiro(12)))) == 0
    @test st.state_sampler.batch_m == 10 && isnan(collapsed_acceptance(st).rate_adapt) && collapsed_acceptance(st).prop == 0

    ## (b) with thin: draw s is sweep 3s, adaptive up to s = 6 (sweep 18 <= 20 < 21)
    p = CMC.InputParams(M=30, thin=3, scale_data=(true, true), verbose=false, model="marginal", collapsed_adapt=20, burnin_hold=0)
    rng = Xoshiro(10)
    st, input, out = CMC.dpm!(CMC.dpm_init(raw, pr, p; rng=rng)...; rng=rng)
    @test n_eff_warn(adapt_logs(() -> CMC.effects(out, input; rng=Xoshiro(1), burn=5, n_g0=0))) == 1
    @test n_eff_warn(adapt_logs(() -> CMC.effects(out, input; rng=Xoshiro(1), burn=6, n_g0=0))) == 0

    ## no warnings with the move off (collapsed_move = :none, explicit for both since Phase 6f)
    for (model, J) in (("gaussian", 1), ("marginal", 3))
        p = CMC.InputParams(; M=10, scale_data=(true, true), verbose=false, model=model, collapsed_adapt=20, collapsed_move=:none,
                            burnin_hold=0)
        @test p.collapsed_move == :none
        rng = Xoshiro(11)
        st, input, out = CMC.dpm_init(raw, setup_default_priors(raw; J=J), p; rng=rng)
        logs, (st, input, out) = warn_logs(() -> CMC.dpm!(st, input, out; rng=rng))
        @test n_dpm_warn(logs) == 0
        @test n_eff_warn(adapt_logs(() -> CMC.effects(out, input; rng=Xoshiro(1), burn=0, n_g0=0))) == 0
    end
end

@testset "Phase 6f: the gaussian default runs the move; adaptation warnings" begin
    data = generate_hedonic_data(150, 4)
    raw = CMC.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
    pr = setup_default_priors(raw; J=1)
    ## defaults (collapsed_move = :all) with a short adaptation: the move runs and adapts
    p = CMC.InputParams(M=30, scale_data=(true, true), verbose=false, model="gaussian", collapsed_adapt=20)
    @test p.collapsed_move == :all
    rng = Xoshiro(8)
    st, input, out = CMC.dpm_init(raw, pr, p; rng=rng)
    @test size(st.state_sampler.collapsed.Cinv) == (5, 5)
    logs, (st, input, out) = warn_logs(() -> CMC.dpm!(st, input, out; rng=rng))
    a = collapsed_acceptance(st)
    ## proposals in the adaptive sweeps 1-20 and after them (the Hessians at sweeps 10 and 20 of
    ## this early gaussian chain are not positive definite, so nhess stays 0 here)
    @test !isnan(a.rate_adapt) && a.prop > 0 && 0 <= a.rate <= 1
    @test n_dpm_warn(logs) == 0                                  # 30 > collapsed_adapt sweeps
    ## (b) effects warns while a kept draw is adaptive (sweeps 1-20)
    for (burn, w) in ((0, 1), (19, 1), (20, 0))
        @test n_eff_warn(adapt_logs(() -> CMC.effects(out, input; rng=Xoshiro(1), burn=burn, n_g0=0))) == w
    end
    ## (a) dpm! warns while the chain has run <= collapsed_adapt sweeps, also with verbose = false
    p = CMC.InputParams(M=10, scale_data=(true, true), verbose=false, model="gaussian", collapsed_adapt=20)
    rng = Xoshiro(9)
    st, input, out = CMC.dpm_init(raw, pr, p; rng=rng)
    logs, (st, input, out) = warn_logs(() -> CMC.dpm!(st, input, out; rng=rng))   # sweeps 1-10
    @test n_dpm_warn(logs) == 1 && !isnan(collapsed_acceptance(st).rate_adapt) && collapsed_acceptance(st).prop == 0
    @test n_eff_warn(adapt_logs(() -> CMC.effects(out, input; rng=Xoshiro(1), burn=0, n_g0=0))) == 1
    ## test mode skips the move: no warning (a)
    st, input, out = CMC.dpm_init(raw, pr, p; rng=Xoshiro(12))
    @test n_dpm_warn(adapt_logs(() -> CMC.dpm!(st, input, out; test=true, rng=Xoshiro(12)))) == 0
    @test collapsed_acceptance(st).prop == 0
end

end

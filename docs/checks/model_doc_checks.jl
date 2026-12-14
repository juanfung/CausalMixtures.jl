# docs/checks/model_doc_checks.jl -- checks of docs/model_and_computation.md against the code.
#
#     julia --project=. docs/checks/model_doc_checks.jl
#
# Each closed form is written here AS THE DOCUMENT STATES IT (the `doc_*` functions), independently
# of src/, and compared with the code on random inputs. The randomized checks use fixed seeds.
# Sections refer to the document. Runs in about a minute, including the review spot checks S1-S4.

using Test, Random, LinearAlgebra, Statistics, Distributions, Logging
using CausalMixtures
const CM = CausalMixtures

## a random 3 x 3 covariance with sigma11 = 1
function rand_sigma(rng)
    while true
        A = randn(rng, 3, 3)
        S = A * A' + 0.3I
        D = Diagonal([1 / sqrt(S[1, 1]), 1.0, 1.0])   # rescale row and column 1
        S = D * S * D
        S[1, 1] = 1.0
        isposdef(Symmetric(S)) && return Matrix(Symmetric(S))
    end
end

## a small Design A state: hedonic data, C3 priors, a few default sweeps (warnings silenced)
function small_state(; model = "marginal", slopes = :common, n = 80, M = 30, seed = 11, kw...)
    data = generate_hedonic_data(n, seed)
    raw = CM.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
    p = CM.InputParams(; M = M, scale_data = (true, true), verbose = false, model = model, slopes = slopes, kw...)
    pr = setup_default_priors(raw; J = model == "gaussian" ? 1 : 6, slopes = slopes)
    rng = Xoshiro(seed)
    st, input, out = with_logger(NullLogger()) do
        CM.dpm!(CM.dpm_init(raw, pr, p; rng = rng)...; rng = rng)
    end
    return st, input, out
end

## the reviewers' variant (n = 60, J = 5, burnin_hold = 0), used by the spot checks S1-S4
function small_state_rv(; model = "marginal", slopes = :common, n = 60, M = 20, seed = 3, J = 5, kw...)
    data = generate_hedonic_data(n, seed)
    raw = CM.RawData(data.formulas.formula_y, data.formulas.formula_d, data.df)
    p = CM.InputParams(; M = M, scale_data = (true, true), verbose = false, model = model, slopes = slopes,
                       burnin_hold = 0, kw...)
    pr = setup_default_priors(raw; J = J, slopes = slopes)
    rng = Xoshiro(seed)
    st, input, out = with_logger(NullLogger()) do
        CM.dpm!(CM.dpm_init(raw, pr, p; rng = rng)...; rng = rng)
    end
    return st, input, out
end

@testset "model_and_computation.md checks" begin

## --------------------------------------------------------------------------- #
## §2.3: the restricted inverse-Wishart. nu_Omega = rho, by Monte Carlo.
## Document: Sigma ~ NobileWishart(rho, Psi) gives delta | Omega ~ N(c, Omega / Psi11) and
## Omega ~ IW_2(rho, Psi_22.1), so E[Omega] = Psi_22.1 / (rho - 3), E[delta] = c,
## E[(delta - c)(delta - c)'] = E[Omega] / Psi11.
@testset "§2.3 nu_Omega = rho (Monte Carlo, 1e5 draws)" begin
    rng = Xoshiro(20261213)
    rho = 10
    for R in (Matrix(Diagonal([0.1, 0.153, 0.153])), [0.1 0.03 -0.02; 0.03 0.2 0.05; -0.02 0.05 0.12])
        Psi = rho .* R
        Psi11 = Psi[1, 1]
        c = Psi[2:3, 1] ./ Psi11
        P221 = Psi[2:3, 2:3] - Psi[2:3, 1] * Psi[1, 2:3]' ./ Psi11
        N = 100_000
        Os = zeros(N, 3); ds = zeros(N, 2); dd = zeros(N, 3)
        for t in 1:N
            S = NobileWishart(rng, rho, Psi)
            d, O = CM.sigma_delta_omega(S)
            Os[t, :] = [O[1, 1], O[1, 2], O[2, 2]]
            ds[t, :] = d
            e = d .- c
            dd[t, :] = [e[1]^2, e[1] * e[2], e[2]^2]
        end
        EO = P221 ./ (rho - 3)
        target = [EO[1, 1], EO[1, 2], EO[2, 2]]
        z(col, mu) = (mean(col) - mu) / (std(col) / sqrt(N))
        for k in 1:3
            @test abs(z(Os[:, k], target[k])) < 4.5
            @test abs(z(dd[:, k], target[k] / Psi11)) < 4.5
        end
        @test all(abs(z(ds[:, k], c[k])) < 4.5 for k in 1:2)
        ## the alternative convention nu_Omega = rho + 1 (E = Psi_22.1 / (rho - 2)) is rejected
        @test abs(z(Os[:, 1], P221[1, 1] / (rho - 2))) > 10
    end
end

## --------------------------------------------------------------------------- #
## §3.3: the R2 observed-data score
doc_r2(mu, S, y, d, g) = begin
    o = d == 1 ? 2 : 3
    s = 2d - 1
    cm = mu[1] + g + S[1, o] / S[o, o] * (y - mu[o])
    cv = S[1, 1] - S[1, o]^2 / S[o, o]
    logpdf(Normal(mu[o], sqrt(S[o, o])), y) + log(cdf(Normal(), s * cm / sqrt(cv)))
end
@testset "§3.3 R2 score = N(y | mu_o, S_oo) Phi(...) with the shift g" begin
    rng = Xoshiro(1)
    for _ in 1:200
        A = randn(rng, 3, 3); S = A * A' + 0.5I
        mu = (randn(rng), randn(rng), randn(rng))
        y, d, g = randn(rng), rand(rng, 0:1), randn(rng)
        @test CM.r2_score(mu, S, y, d, g) ≈ doc_r2(mu, S, y, d, g) rtol = 1e-10
        ## and it is the integral of N3 over y_miss and the half-line of z~_d that agrees with d
        o = d == 1 ? 2 : 3
        B = MvNormal([mu[1], mu[o]], Symmetric(S[[1, o], [1, o]]))
        K = S[1, o] / S[o, o]; v = S[1, 1] - K * S[1, o]
        pr = d == 1 ? ccdf(Normal(mu[1] + K * (y - mu[o]), sqrt(v)), -g) : cdf(Normal(mu[1] + K * (y - mu[o]), sqrt(v)), -g)
        @test CM.r2_score(mu, S, y, d, g) ≈ logpdf(Normal(mu[o], sqrt(S[o, o])), y) + log(pr) rtol = 1e-8
    end
end

## --------------------------------------------------------------------------- #
## §3.6: the latent-data conditionals (LatentMoments), as stated
function doc_latent(S)
    s12, s13, s22, s23, s33 = S[1, 2], S[1, 3], S[2, 2], S[2, 3], S[3, 3]
    c0d = (s22 * s13 - s23 * s12) / (s22 - s12^2)
    c0y = (s23 - s13 * s12) / (s22 - s12^2)
    w0 = s33 - (s13^2 * s22 - 2s12 * s13 * s23 + s23^2) / (s22 - s12^2)
    ## controls: swap 2 <-> 3 and the arms
    c1d = (s33 * s12 - s23 * s13) / (s33 - s13^2)
    c1y = (s23 - s12 * s13) / (s33 - s13^2)
    w1 = s22 - (s12^2 * s33 - 2s12 * s13 * s23 + s23^2) / (s33 - s13^2)
    D = s22 * s33 - s23^2
    sd1 = (s33 * s12 - s23 * s13) / D
    sd0 = (s22 * s13 - s23 * s12) / D
    wd = 1 - (s12^2 * s33 - 2s12 * s13 * s23 + s13^2 * s22) / D
    return (c1d, c1y, w1, c0d, c0y, w0, sd1, sd0, wd)
end
@testset "§3.6 LatentMoments = the stated conditionals" begin
    rng = Xoshiro(2)
    for _ in 1:200
        S = rand_sigma(rng)
        lm = CM.LatentMoments(S)
        got = (lm.c1d, lm.c1y, lm.omega1, lm.c0d, lm.c0y, lm.omega0, lm.sd1, lm.sd0, lm.omega_d)
        @test all(isapprox.(got, doc_latent(S); rtol = 1e-10))
    end
end

## --------------------------------------------------------------------------- #
## §3.5 (R3): log density of sigma23 = -(rho+4)/2 log|Sigma| - tr(rho R Sigma^-1)/2, up to a constant
@testset "§3.5 sigma23_logdens = restricted-IW density along sigma23" begin
    rng = Xoshiro(3)
    for _ in 1:100
        S = rand_sigma(rng)
        A = randn(rng, 3, 3); V = A * A' + I
        nu = rand(rng, 5:30)
        f(s) = (T = copy(S); T[2, 3] = T[3, 2] = s; -(nu + 4) / 2 * logdet(T) - tr(V * inv(T)) / 2)
        L, U = CM.sigma23_interval(S)
        s1, s2 = L + (U - L) * rand(rng), L + (U - L) * rand(rng)
        @test CM.sigma23_logdens(S, s1, V, nu) - CM.sigma23_logdens(S, s2, V, nu) ≈ f(s1) - f(s2) rtol = 1e-8 atol = 1e-8
        @test L ≈ S[1, 2] * S[1, 3] - sqrt((S[2, 2] - S[1, 2]^2) * (S[3, 3] - S[1, 3]^2))
        @test CM.sigma23_logdens(S, U + 1e-6, V, nu) == -Inf
    end
end

## --------------------------------------------------------------------------- #
## §3.7: Escobar-West, parameters as stated (replayed with the same random stream)
@testset "§3.7 alpha | eta, k: Escobar-West mixture" begin
    st, input, _ = small_state(M = 5)
    a, b, n, k = input.priors.prior_dp.alpha_shape, input.priors.prior_dp.alpha_rate, input.dims.n, st.state_dp.J
    for seed in 1:20
        st.state_dp.alpha = 0.3 + seed / 10
        al = st.state_dp.alpha
        r1, r2 = Xoshiro(seed), Xoshiro(seed)
        CM.update_alpha!(r1, st, input)
        eta = rand(r2, Beta(al + 1, n))
        odds = (a + k - 1) / (n * (b - log(eta)))
        shape = rand(r2) < odds / (1 + odds) ? a + k : a + k - 1
        @test st.state_dp.alpha == rand(r2, Gamma(shape, 1 / (b - log(eta))))
    end
end

## --------------------------------------------------------------------------- #
## §3.8: (m, tau2) | a, as stated (replayed with the same random stream)
@testset "§3.8 update_hyper!: m | a, tau2 then tau2 | a, m" begin
    ## the default mu_m = 0, and a nonzero mu_m so that the mu_m / V_m term is visible
    for sl in (:common, :cluster), mu_set in (nothing, [0.7, -1.3, 2.1])
        st, input, _ = small_state(slopes = sl, M = 20, burnin_hold = 0)
        D = CM.DesignA(input)
        CM.sync_hyper!(st, D)
        @test D.mu_m == zeros(3)
        mu_set === nothing || (D.mu_m .= mu_set)
        h = st.state_hyper
        pos = D.cidx[D.icidx]
        occ = findall(>(0), st.state_dp.njs)
        k = length(occ)
        A = [st.state_theta[j].beta[pos[l]] for j in occ, l in 1:3]
        tau2_old = copy(h.tau2)
        r1, r2 = Xoshiro(5), Xoshiro(5)
        CM.update_hyper!(r1, st, D)
        mu_m = mu_set === nothing ? zeros(3) : mu_set
        Vm, s2 = [0.25, 1.0, 1.0], [0.25, 1.0, 1.0]   # C3: V_m and s^2
        @test D.Vm ≈ Vm && D.tau_shape == 3 && D.tau_scale ≈ 2 .* s2
        m = zeros(3)
        for l in 1:3
            P = 1 / Vm[l] + k / tau2_old[l]
            m[l] = (mu_m[l] / Vm[l] + sum(A[:, l]) / tau2_old[l]) / P + randn(r2) / sqrt(P)
        end
        t2 = [rand(r2, InverseGamma(3 + k / 2, 2s2[l] + sum((A[:, l] .- m[l]) .^ 2) / 2)) for l in 1:3]
        @test h.m ≈ m && h.tau2 ≈ t2
    end
end

## --------------------------------------------------------------------------- #
## §2.2 / §3.4: r_k | Omega_1..K ~ Gamma(a_r + K rho / 2, rate b_r + (rho/2) sum_j (Omega_j^-1)_kk)
@testset "§2.2 update_sigma_scale!: Gamma(a_r + K rho/2, b_r + rho/2 sum (Omega^-1)_kk)" begin
    st, input, _ = small_state(M = 20, burnin_hold = 0)
    rho = input.priors.prior_theta.prior_Sigma.rho
    ar, br = input.params.r_shape, input.params.r_rate
    @test ar == 2.0 && br ≈ 2 / 0.153
    occ = findall(>(0), st.state_dp.njs)
    s = zeros(2)
    for j in occ
        S = st.state_theta[j].Sigma
        O = S[2:3, 2:3] - S[2:3, 1] * S[1, 2:3]'          # Omega = Sigma_uu - delta delta'
        s .+= diag(inv(O))
    end
    r1, r2 = Xoshiro(9), Xoshiro(9)
    CM.update_sigma_scale!(r1, st, input)
    K = length(occ)
    @test st.state_hyper.r ≈ [rand(r2, Gamma(ar + K * rho / 2, 1 / (br + rho / 2 * s[k]))) for k in 1:2]
end

## --------------------------------------------------------------------------- #
## §3.10: the Heckman observed-data log-likelihood, as stated
function doc_obs_loglik(beta, S, X, W, y, d, idx)
    kz, kx = size(W, 2), size(X, 2)
    ll = 0.0
    for i in idx
        s = dot(W[i, :], beta[1:kz])
        if d[i] == 1
            r = y[i] - dot(X[i, :], beta[kz+1:kz+kx])
            ll += logpdf(Normal(0, sqrt(S[2, 2])), r) + log(cdf(Normal(), (s + S[1, 2] / S[2, 2] * r) / sqrt(1 - S[1, 2]^2 / S[2, 2])))
        else
            r = y[i] - dot(X[i, :], beta[kz+kx+1:end])
            ll += logpdf(Normal(0, sqrt(S[3, 3])), r) + log(cdf(Normal(), -(s + S[1, 3] / S[3, 3] * r) / sqrt(1 - S[1, 3]^2 / S[3, 3])))
        end
    end
    return ll
end
@testset "§3.10 obs_loglik = the Heckman likelihood" begin
    rng = Xoshiro(4)
    n, kz, kx = 40, 3, 2
    X = hcat(ones(n), randn(rng, n, kx - 1)); W = hcat(ones(n), randn(rng, n, kz - 1))
    for _ in 1:50
        beta = randn(rng, kz + 2kx); S = rand_sigma(rng)
        y = randn(rng, n); d = rand(rng, 0:1, n)
        idx = sort(unique(rand(rng, 1:n, 25)))
        @test CM.obs_loglik(beta, S, X, W, y, d, idx) ≈ doc_obs_loglik(beta, S, X, W, y, d, idx) rtol = 1e-10
    end
end

## --------------------------------------------------------------------------- #
## §3.10: the collapsed move's target = log N(a | m_I, V_I) + log N(delta | c, Omega / Psi11)
##       + sum_i obs_loglik_i, with Omega_j and everything outside the block held fixed
@testset "§3.10 collapsed_logtarget = conditional prior x observed-data likelihood ($model, $mv)" for (model, mv) in
        (("marginal", :all), ("marginal", :outcome), ("gaussian", :all))
    st, input, _ = small_state(model = model, collapsed_move = mv, M = 20, burnin_hold = 0, collapsed_adapt = 0)
    rng = Xoshiro(6)
    if model == "marginal"
        D = CM.DesignA(input); CM.sync_hyper!(st, D)
        j = argmax(st.state_dp.njs)
        idx = st.state_dp.members[j]
        mI, VI = D.mu_c[D.icidx], Diagonal(diag(D.Vc)[D.icidx])       # (m, diag tau2)
        sel = mv == :all ? (1:3) : (2:3)
        mI, VI = mI[sel], Matrix(VI)[sel, sel]
        pos = D.cidx[D.icidx][sel]
    else
        D = nothing; j = 1; idx = 1:input.dims.n
        pb = input.priors.prior_theta.prior_beta
        pos = CM.collapsed_intercepts(input)[mv == :all ? (1:3) : (2:3)]
        mI, VI = pb.mu[pos], pb.Vcov[pos, pos]                          # independent C3 prior
    end
    rp = CM.RidgePrior(PriorSigma(input.priors.prior_theta.prior_Sigma.rho, CM.sigma_R(st, input)))
    blk = CM.collapsed_block(st, input, j, D, rp)
    S0 = st.state_theta[j].Sigma; beta0 = st.state_theta[j].beta
    O = S0[2:3, 2:3] - S0[2:3, 1] * S0[1, 2:3]'
    function doc_target(t)
        beta = copy(beta0); beta[pos] = t[1:length(pos)]
        dl = t[end-1:end]
        S = [1.0 dl'; dl O + dl * dl']
        logpdf(MvNormal(mI, Symmetric(VI)), t[1:length(pos)]) + logpdf(MvNormal(rp.c, Symmetric(O ./ rp.Psi11)), dl) +
            doc_obs_loglik(beta, S, input.data.X, input.data.W, input.data.y.a, input.data.d, idx)
    end
    t0 = CM.collapsed_theta(blk)
    for _ in 1:20
        t1 = t0 .+ 0.05 .* randn(rng, length(t0)); t2 = t0 .+ 0.05 .* randn(rng, length(t0))
        @test CM.collapsed_logtarget(blk, t1, input) - CM.collapsed_logtarget(blk, t2, input) ≈
              doc_target(t1) - doc_target(t2) rtol = 1e-8 atol = 1e-8
    end
end

## --------------------------------------------------------------------------- #
## §4.1: TT and TUT of a mixture at one unit, as stated
function doc_te(betas, Sigmas, pis, x, w, kz, kx)
    nt = dt = nu = du = 0.0
    for j in eachindex(pis)
        b, S = betas[j], Sigmas[j]
        s = dot(w, b[1:kz]); Dl = dot(x, b[kz+1:kz+kx] - b[kz+kx+1:end])
        P, ph = cdf(Normal(), s), pdf(Normal(), s)
        nt += pis[j] * P * (Dl + (S[1, 2] - S[1, 3]) * ph / P); dt += pis[j] * P
        nu += pis[j] * (1 - P) * (Dl - (S[1, 2] - S[1, 3]) * ph / (1 - P)); du += pis[j] * (1 - P)
    end
    return nt / dt, nu / du
end
@testset "§4.1 te_point = closed-form TT and TUT" begin
    rng = Xoshiro(7)
    kz, kx = 3, 2
    for _ in 1:100
        J = rand(rng, 1:5)
        betas = [randn(rng, kz + 2kx) for _ in 1:J]; Sigmas = [rand_sigma(rng) for _ in 1:J]
        pis = rand(rng, Dirichlet(ones(J)))
        x, w = vcat(1.0, randn(rng, kx - 1)), vcat(1.0, randn(rng, kz - 1))
        @test all(isapprox.(CM.te_point(betas, Sigmas, pis, x, w, kz, kx), doc_te(betas, Sigmas, pis, x, w, kz, kx); rtol = 1e-9))
    end
end

## §4.1: effects() with weights = :mean and n_g0 = 0 equals the stated per-draw PATE, PATT, PATU
@testset "§4.1 effects: PATE over the sample's covariates, PATT/PATU over treated/untreated units, sd(y) scale" begin
    st, input, out = small_state(M = 20, burnin_hold = 0, collapsed_move = :none)
    e = CM.effects(out, input; n_g0 = 0, weights = :mean, rng = Xoshiro(1))
    X, W, d = input.data.X, input.data.W, input.data.d
    kz, kx, sy = input.dims.kz, input.dims.kx, input.data.y.s[1]
    for s in (1, 10, 20)
        dp, th = out.out_dp[s], out.out_theta[s]
        occ = findall(>(0), dp.njs)
        pis = dp.njs[occ] ./ sum(dp.njs[occ])
        betas = [th[j].beta for j in occ]; Sigmas = [th[j].Sigma for j in occ]
        pate = sy * mean(sum(pis[j] * dot(X[i, :], betas[j][kz+1:kz+kx] - betas[j][kz+kx+1:end]) for j in eachindex(occ)) for i in 1:size(X, 1))
        patt = sy * mean(doc_te(betas, Sigmas, pis, X[i, :], W[i, :], kz, kx)[1] for i in findall(==(1), d))
        patu = sy * mean(doc_te(betas, Sigmas, pis, X[i, :], W[i, :], kz, kx)[2] for i in findall(==(0), d))
        @test e.pate[s] ≈ pate rtol = 1e-9
        @test e.patt[s] ≈ patt rtol = 1e-9
        @test e.patu[s] ≈ patu rtol = 1e-9
    end
end

## --------------------------------------------------------------------------- #
## §1-2 against the Geweke forward simulator prior_draw (src/prior_predictive.jl, used by
## test/GewekeHarness.jl): the default priors built by setup_default_priors and DesignA are the
## document's, and the forward draws have the moments the document implies.
@testset "§1-2 default priors = the document's; prior_draw moments" begin
    st, input, _ = small_state(M = 1, burnin_hold = 0)
    pr = input.priors
    @test pr.prior_theta.prior_Sigma.rho == 10
    @test pr.prior_theta.prior_Sigma.R ≈ Diagonal([0.1, 0.153, 0.153])
    @test pr.prior_dp.alpha_shape == 2 && pr.prior_dp.alpha_rate == 2 && pr.prior_dp.J == 6
    D = CM.DesignA(input)
    kz, kx = input.dims.kz, input.dims.kx
    V0 = diag(pr.prior_theta.prior_beta.Vcov)
    @test V0 ≈ vcat(0.25, fill(0.25, kz - 1), 1.0, fill(1.0, kx - 1), 1.0, fill(1.0, kx - 1))  # :common slopes N(0, 1)
    @test D.m_aux == 2
    ## the Geweke spec is the same prior
    spec = PriorSpec(slopes = :common, sd_intercept = 1, sd_intercept_d = 0.5, sd_probit = 0.5, sd_outcome = 1.0,
                     rho = 10, r = 0.153, alpha_shape = 2.0, alpha_rate = 2.0, hierarchical = true,
                     r_shape = 2.0, r_rate = 2 / 0.153)
    X, W = input.data.X, input.data.W
    rng = Xoshiro(8)
    N = 40_000
    al = zeros(N); ad = Float64[]; a1 = Float64[]; s22 = Float64[]; s12 = Float64[]; r1 = zeros(N); bsl = zeros(N, 2); kk = zeros(N)
    okz = true
    for t in 1:N
        r = prior_draw(spec, X, W; rng = rng)
        al[t] = r.alpha; r1[t] = r.r[1]; kk[t] = length(r.counts)
        bsl[t, :] = [r.slopes[1][1], r.slopes[2][1]]
        push!(ad, r.gam[1][1]); push!(a1, r.b1[1][1]); push!(s22, r.Sigma[1][2, 2]); push!(s12, r.Sigma[1][1, 2])
        ## the observation equation: d = 1(d* > 0), y = d y1 + (1 - d) y0
        okz &= r.d == Int.(r.z[:, 1] .> 0) && r.y == ifelse.(r.d .== 1, r.z[:, 2], r.z[:, 3])
    end
    @test okz
    z(x, mu) = (mean(x) - mu) / (std(x) / sqrt(length(x)))
    @test abs(z(al, 1.0)) < 4.5                          # alpha ~ Gamma(2, rate 2): mean 1
    @test abs(z(r1, 0.153)) < 4.5                         # r_k ~ Gamma(2, rate 2/0.153): mean 0.153
    @test abs(z(ad .^ 2, 0.25 + 0.25)) < 4.5              # Var a_d = V_m + E tau2 = 2 s_d^2
    @test abs(z(a1 .^ 2, 1.0 + 1.0)) < 4.5                # Var a_1 = 2
    @test abs(z(s12 .^ 2, 10 * 0.153 / 7)) < 4.5          # E delta_1^2 = E Omega_11 / Psi11 = rho E r / (rho - 3)
    @test abs(z(s22, 2 * 10 * 0.153 / 7)) < 4.5           # E sigma22 = E Omega_11 + E delta_1^2
    @test abs(z(bsl[:, 1] .^ 2, 0.25)) < 4.5 && abs(z(bsl[:, 2] .^ 2, 1.0)) < 4.5   # shared slopes
    ## E[k] under the CRP, E_alpha[ sum_i alpha / (alpha + i - 1) ], by quadrature over Gamma(2, 2)
    n = size(X, 1)
    g = Gamma(2.0, 0.5)
    xs = range(1e-6, 40, length = 200_001)
    Ek = sum(pdf(g, a) * sum(a / (a + i - 1) for i in 1:n) for a in xs) * step(xs)
    @test abs(z(kk, Ek)) < 4.5
end

## --------------------------------------------------------------------------- #
## Spot checks S1-S4 from the formula review (§3.2, §3.3 draw, §3.4, §3.10 adaptation)
## ---------------------------------------------------------------------------
## S1. §3.2 collapsed predictive, built from scratch as the document states it:
## Q_{j,-i} = V_c^-1 + sum_{l in S_j \ i} H_l' Sigma^-1 H_l, r = V_c^-1 mu_c + sum H_l' Sigma^-1 z~_l,
## mu = H_i Q^-1 r, S = Sigma + H_i Q^-1 H_i'; compared with the code's post_cache!/predictive!.
## Plus a Monte Carlo check that this IS the predictive (beta ~ N(Q^-1 r, Q^-1), z = H beta + e).
@testset "S1 §3.2 collapsed predictive (:$sl)" for sl in (:cluster, :common)
    st, input, _ = small_state_rv(slopes = sl)
    D = CM.DesignA(input); CM.sync_hyper!(st, D)
    b = CM.global_slopes(st, D)
    j = argmax(st.state_dp.njs)
    mem = st.state_dp.members[j]
    i = mem[1]; rest = mem[2:end]
    Sig = st.state_theta[j].Sigma; Si = inv(Sig)
    Hc(l) = CM.cluster_row(D.Wc, D.Xc, l)
    zt(l) = collect(CM.ztilde(st, D, b, l))
    Q = inv(D.Vc) + sum(Hc(l)' * Si * Hc(l) for l in rest)
    r = inv(D.Vc) * D.mu_c + sum(Hc(l)' * Si * zt(l) for l in rest)
    mu_doc = Hc(i) * (Q \ r); S_doc = Sig + Hc(i) * (Q \ Hc(i)')
    st_ = CM.cluster_stats(st, D, b, rest)
    pc = CM.post_cache!(CM.PostCache(length(D.cidx)), st_, D, Matrix(inv(Symmetric(Sig))))
    S = zeros(3, 3)
    mu = CM.predictive!(S, pc, Sig, D, i)
    @test collect(mu) ≈ mu_doc rtol = 1e-9
    @test S ≈ S_doc rtol = 1e-9
    rng = Xoshiro(1); N = 200_000
    C = cholesky(Symmetric(inv(Q))).L; Ls = cholesky(Symmetric(Sig)).L; m = Q \ r
    Z = reduce(hcat, (Hc(i) * (m + C * randn(rng, length(m))) + Ls * randn(rng, 3) for _ in 1:N))
    @test maximum(abs, vec(mean(Z, dims = 2)) - mu_doc) < 0.02
    @test maximum(abs, cov(Z') - S_doc) < 0.03
end

## ---------------------------------------------------------------------------
## S2. §3.3 step 4 (r2_draw): z~_d ~ N(mu_d + S_do/S_oo (y - mu_o), S_dd - S_do^2/S_oo) truncated at -g,
## then y_miss | (z~_d, y) the normal conditional of N3(mu, S). Moments by Monte Carlo vs theory.
@testset "S2 §3.3 R2 latent draw, d = $d" for d in (0, 1)
    rng = Xoshiro(10 + d)
    A = randn(rng, 3, 3); S = A * A' + 0.5I
    mu = (0.3, -0.2, 0.5); y = 0.4; g = 0.25
    o, mi = d == 1 ? (2, 3) : (3, 2)
    cm = mu[1] + S[1, o] / S[o, o] * (y - mu[o]); cv = S[1, 1] - S[1, o]^2 / S[o, o]
    T = d == 1 ? truncated(Normal(cm, sqrt(cv)), -g, Inf) : truncated(Normal(cm, sqrt(cv)), -Inf, -g)
    ## y_miss | (z_d, z_o) = a + k1 z_d, variance v
    I2 = [1, o]
    K = S[mi, I2]' / S[I2, I2]
    v = S[mi, mi] - (K * S[I2, mi])[1]
    a0 = mu[mi] - K[1] * mu[1] + K[2] * (y - mu[o])
    Ezm = a0 + K[1] * mean(T); Vzm = v + K[1]^2 * var(T); Czd = K[1] * var(T)
    N = 400_000
    D = [CM.r2_draw(rng, mu, S, y, d, g) for _ in 1:N]
    zd = first.(D); zo = [x[o] for x in D]; zm = [x[mi] for x in D]
    @test all(zo .== y)
    @test all(d == 1 ? zd .> -g : zd .< -g)
    se(x) = std(x) / sqrt(N)
    @test abs(mean(zd) - mean(T)) < 5se(zd)
    @test abs(mean(zm) - Ezm) < 5se(zm)
    @test abs(var(zm) - Vzm) < 0.01 * Vzm
    @test abs(cov(zd, zm) - Czd) < 0.01 * abs(Czd) + 5e-3
end

## ---------------------------------------------------------------------------
## S3. §3.4 Sigma_j ~ IW(rho + n_j, rho R + sum e e') restricted, R with the current r: replay the RNG.
## And §3.4 b ~ N(P^-1 s, P^-1) with P, s as stated (built per unit, not per cluster), replayed.
@testset "S3 §3.4 Sigma_j and b full conditionals (replay)" begin
    st, input, _ = small_state_rv()
    rho = input.priors.prior_theta.prior_Sigma.rho
    R = copy(input.priors.prior_theta.prior_Sigma.R); R[2, 2], R[3, 3] = st.state_hyper.r
    X, W = input.data.X, input.data.W; sd = st.state_data
    st2 = deepcopy(st)
    r1, r2 = Xoshiro(77), Xoshiro(77)
    CM.update_marginal_sigmas!(r1, st, input)
    for j in 1:st2.state_dp.J
        th = st2.state_theta[j]
        U = rho .* R
        for i in st2.state_dp.members[j]
            md, m1, m0 = CM.unit_mean(X, W, th.beta, i)
            e = [sd.dstar[i] - md, sd.y1[i] - m1, sd.y0[i] - m0]
            U += e * e'
        end
        @test st.state_theta[j].Sigma ≈ NobileWishart(r2, rho + length(st2.state_dp.members[j]), U)
    end
    ## b
    st3 = deepcopy(st)
    D = CM.DesignA(input); CM.sync_hyper!(st3, D)
    pb = input.priors.prior_theta.prior_beta
    gidx, cidx = D.gidx, D.cidx
    Vg = pb.Vcov[gidx, gidx]
    P = inv(Vg); s = inv(Vg) * pb.mu[gidx]
    for i in 1:input.dims.n
        j = st3.state_dp.labels[i]
        th = st3.state_theta[j]; Si = inv(th.Sigma)
        Hfull = CM.cluster_row(W, X, i)
        Hg = Hfull[:, gidx]; Hcb = Hfull[:, cidx]
        z = [sd.dstar[i], sd.y1[i], sd.y0[i]]
        P += Hg' * Si * Hg
        s += Hg' * Si * (z - Hcb * th.beta[cidx])
    end
    r1, r2 = Xoshiro(78), Xoshiro(78)
    CM.update_global_slopes!(r1, st3, D)
    C = cholesky(Symmetric(P))
    bdoc = C \ s + C.U \ randn(r2, length(s))
    @test st3.state_theta[1].beta[gidx] ≈ bdoc rtol = 1e-8
end

## ---------------------------------------------------------------------------
## S4. §3.10 adaptation recursion: log lambda += t^-0.6 (min(1, ratio) - 0.30), and the proposal
## covariance lambda^2 (n_j Cinv + P_prior)^-1, replayed on one cluster at an adaptive non-Hessian sweep.
@testset "S4 §3.10 Robbins-Monro step and proposal" begin
    st, input, _ = small_state_rv(collapsed_move = :all, collapsed_adapt = 10_000)
    D = CM.DesignA(input); CM.sync_hyper!(st, D)
    ca = st.state_sampler.collapsed
    rp = CM.RidgePrior(PriorSigma(input.priors.prior_theta.prior_Sigma.rho, CM.sigma_R(st, input)))
    j = argmax(st.state_dp.njs)
    blk = CM.collapsed_block(st, input, j, D, rp)
    lam0, t0 = ca.lambda, ca.nrm; Cinv = copy(ca.Cinv)
    nj = length(blk.idx)
    th = CM.collapsed_theta(blk)
    Pprior = cat(inv(Matrix(Diagonal(diag(D.Vc)[D.icidx]))), rp.Psi11 .* inv(CM.sigma_delta_omega(st.state_theta[j].Sigma)[2]); dims = (1, 2))
    Sprop = lam0^2 * inv(nj .* Cinv + Pprior)
    U = cholesky(Symmetric(nj .* Cinv + Pprior)).U
    r2 = Xoshiro(5)
    tp = th .+ lam0 .* (U \ randn(r2, length(th)))
    @test U' * U ≈ nj .* Cinv + Pprior
    la = CM.collapsed_logtarget(blk, tp, input) - CM.collapsed_logtarget(blk, th, input)
    acc = log(rand(r2)) < la
    lam_doc = exp(log(lam0) + (t0 + 1)^(-0.6) * (min(1.0, exp(la)) - 0.30))
    CM.collapsed_cluster!(Xoshiro(5), st, input, blk, ca, true, false)
    @test ca.lambda ≈ lam_doc rtol = 1e-12
    @test ca.nrm == t0 + 1
end


end # testset

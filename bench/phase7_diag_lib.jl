# bench/phase7_diag_lib.jl -- shared code of bench/phase7_diag.jl (the Phase 7 stage-1 diagnosis
# runs, docs/briefs/phase7_brief.md section 2) and bench/phase7_diag_summary.jl (the decision rules).
#
# Contents: the rep lists of brief section 1.1, the 6d seed recipe, the trap indicator T_t, the
# L-integrated log joint, the bench-side sweep variant diag_sweep! (labels frozen, b / gamma /
# (m, tau2) held) and the D5 scale-path profile. No src code is changed: diag_sweep! with its
# defaults replays CausalMixtures.marginal_sweep! step for step (checked bit for bit by
# `phase7_diag.jl exp=selftest`).
# Review fixes (2026-12-04): hysteresis_only (chains "in T" only through the start-in-T
# hysteresis); the gamma-held slope draw split into slopes_precision / slopes_given_gamma_moments
# (same draw, now testable). The D1 code path (record!, logjoint, trap_indicator) is unchanged.
using CausalMixtures, Random, Statistics, Printf, Distributions, LinearAlgebra, Serialization
const CM = CausalMixtures

## --------------------------------------------------------------------------- #
## cells, reps, seeds (bench/phase6d.jl, arm D)

const SEED0 = 20261126
const NUNITS = 2000
const THIN = 3
const R2S = (0.95, 0.5)
cellkey(r2::Float64) = join(string.((:mixture, NUNITS, r2, 1.0, "hier")), "|") * "|true"
repseed(r2::Float64, rep::Integer) = Int(hash((cellkey(r2), rep, SEED0)) % typemax(Int32))

## brief section 1.1 (checked against bench/phase6d.shard*.csv by exp=selftest): trapped rep => chains
const TRAPPED = Dict(0.95 => [3 => [2], 4 => [3], 5 => [1], 6 => [1], 14 => [1, 2], 20 => [2], 22 => [1],
                              26 => [4], 27 => [4], 34 => [3], 44 => [4], 45 => [2], 59 => [1]],
                     0.5 => [7 => [3]])
const SLOW = Dict(0.95 => [1, 9, 11, 18, 33, 40, 41, 42, 43, 50, 51, 57, 58],
                  0.5 => [2, 5, 8, 13, 15, 17, 23, 28, 33, 36])
const OKREPS = Dict(0.95 => [2, 7, 8, 10, 12], 0.5 => [1, 3, 9, 14, 37])
trapped_reps(r2) = [p.first for p in TRAPPED[r2]]
trapped_chains(r2, rep) = (i = findfirst(p -> p.first == rep, TRAPPED[r2]); i === nothing ? Int[] : TRAPPED[r2][i].second)
repclass(r2, rep) = rep in trapped_reps(r2) ? "trapped" : rep in SLOW[r2] ? "slow" : rep in OKREPS[r2] ? "ok" : "other"

## arm D settings (bench/phase6d.jl)
diag_params(M::Integer) = CM.InputParams(M=M, thin=THIN, scale_data=(true, true), verbose=false, model="marginal",
                                         slopes=:common, hierarchical=true, sigma_scale=:hier, collapsed_move=:all,
                                         collapsed_steps=1, collapsed_adapt=1000, burnin_hold=0)   # pinned: arm D (stage 6 :auto)

## fill the simulator's population-truth caches, as bench/phase6d.jl does before any task
fill_caches() = for r2 in R2S
    simulate_selection(10 * 7 * 20; scenario=:mixture, r2=r2, iv=1.0, diagnostic=true, rng=Xoshiro(1))
end

## the rep's data and priors (6d: data from Xoshiro(seed); setup_default_priors(raw; sd_intercept_d = 0.5))
function setup_rep(r2::Float64, rep::Integer; J::Integer=20, n::Integer=NUNITS)
    seed = repseed(r2, rep)
    s = simulate_selection(n; scenario=:mixture, r2=r2, iv=1.0, diagnostic=true, rng=Xoshiro(seed))
    raw = CM.RawData(s.formulas.formula_y, s.formulas.formula_d, s.df)
    pr = J == 20 ? setup_default_priors(raw; sd_intercept_d=0.5) : setup_default_priors(raw; sd_intercept_d=0.5, J=J)
    return (seed=seed, sim=s, raw=raw, priors=pr)
end

## 6d arm D chain means (strings, %.6f) of mixture n = 2000: (r2, rep) => (pate, patt, patu) => 4 strings
function load_6d_chain_means(dir::AbstractString="bench")
    res = Dict{Tuple{Float64,Int},Dict{String,Vector{String}}}()
    for f in readdir(dir; join=true)
        occursin(r"phase6d\.shard\d+\.csv$", f) || continue
        for line in Iterators.drop(eachline(f), 1)
            fl = split(line, ",")
            (fl[1] == "mixture" && fl[2] == "2000" && fl[33] == "D") || continue
            d = get!(res, (parse(Float64, fl[3]), parse(Int, fl[7])), Dict{String,Vector{String}}())
            d[String(fl[9])] = String.(split(fl[36], ";"))
            d["rhat_" * fl[9]] = [String(fl[20])]
            d["sep"] = String.(split(fl[37], ";"))
        end
    end
    return res
end

## --------------------------------------------------------------------------- #
## trap indicator T_t (brief section 2, pre-stated): enter when the separated share is > 0.10 for
## 100 consecutive sweeps, exit when it is < 0.03 for 100 consecutive sweeps. The entry or exit
## time is the sweep that completes the 100-sweep run. T0: the state before the first sweep (all
## chains start in T); hi0, lo0: the run lengths carried over from a previous segment (D3).

const T_ENTER, T_EXIT, T_RUN = 0.10, 0.03, 100

function trap_indicator(sep::AbstractVector{<:Real}; T0::Bool=true, hi0::Integer=0, lo0::Integer=0)
    T = falses(length(sep))
    state, hi, lo = T0, hi0, lo0
    events = Tuple{Int,Symbol}[]
    for t in eachindex(sep)
        hi = sep[t] > T_ENTER ? hi + 1 : 0
        lo = sep[t] < T_EXIT ? lo + 1 : 0
        if !state && hi >= T_RUN
            state = true; push!(events, (t, :enter))
        elseif state && lo >= T_RUN
            state = false; push!(events, (t, :exit))
        end
        T[t] = state
    end
    return (T=T, events=events, hi=hi, lo=lo)
end

## the T spells that start with an entry: (entry sweep, duration, censored) with sweeps offset by `off`
function entry_spells(events, nsweeps::Integer; off::Integer=0)
    sp = NamedTuple{(:entry, :dur, :censored),Tuple{Int,Int,Bool}}[]
    for (k, (t, ty)) in enumerate(events)
        ty == :enter || continue
        nx = findnext(e -> e[2] == :exit, events, k + 1)
        push!(sp, nx === nothing ? (entry=off + t, dur=nsweeps - t, censored=true) :
                                   (entry=off + t, dur=events[nx][1] - t, censored=false))
    end
    return sp
end

## first exit (escape from the initial phase, T0 = true); `nothing` if none
first_exit(events) = (k = findfirst(e -> e[2] == :exit, events); k === nothing ? nothing : events[k][1])

## Review fix (2026-12-04): start-in-T hysteresis. A chain starts in T and leaves only after 100
## sweeps below 0.03, so a chain whose share sits in [0.03, 0.10] stays "in T" without ever being
## separated. Flag: in T at some sweep after `after`, but the share never exceeds 0.10 after `after`.
hysteresis_only(sep::AbstractVector{<:Real}, T::AbstractVector{Bool}; after::Integer) =
    after < length(sep) && any(T[(after + 1):end]) && maximum(sep[(after + 1):end]) <= T_ENTER

## --------------------------------------------------------------------------- #
## the L-integrated log joint (brief section 2):
##   log pi = log CRP(c | alpha) + sum_j log f(phi_j) + sum_i log l_i + log p(b) + log p(m, tau2)
##            + log p(r) + log p(alpha),
## log CRP the full EPPF (K log alpha + sum_j log Gamma(n_j) + log Gamma(alpha) - log Gamma(alpha + n)),
## f(phi_j) = N(a_j | m, diag tau2) N(delta_j | c, Omega_j / Psi11) IW_2(Omega_j | rho, Psi_22.1) J(eta_j)
## (the normalized NobileWishart(rho, rho R(r)) prior of Sigma_j in (delta, eta) coordinates,
## eta the log-Cholesky of Omega, J(eta) = log 4 + 3 eta1 + 2 eta3: brief section 4's f), l_i the
## observed-data likelihood obs_loglik on the full beta (b included). Needs no RNG.

function logjoint(st::GibbsState, input::GibbsInput, D::DesignA)
    dp, h = st.state_dp, st.state_hyper
    X, W, y, d = input.data.X, input.data.W, input.data.y.a, input.data.d
    n = input.dims.n
    occ = [j for j in eachindex(dp.njs) if dp.njs[j] > 0]
    K = length(occ)
    al = dp.alpha
    lg = Distributions.loggamma
    lp_crp = K * log(al) + sum(lg(Float64(dp.njs[j])) for j in occ) + lg(al) - lg(al + n)
    ps = input.priors.prior_theta.prior_Sigma
    rp = CM.RidgePrior(CM.PriorSigma(ps.rho, CM.sigma_R(st, input)))
    pos = D.cidx[D.icidx]
    lp_f = lp_lik = 0.0
    for j in occ
        th = st.state_theta[j]
        for l in 1:3
            lp_f += logpdf(Normal(h.m[l], sqrt(h.tau2[l])), th.beta[pos[l]])
        end
        dl, O = CM.sigma_delta_omega(th.Sigma)
        L11 = sqrt(O[1, 1]); L22 = sqrt(O[2, 2] - O[1, 2]^2 / O[1, 1])
        lp_f += logpdf(MvNormal(rp.c, Symmetric(O ./ rp.Psi11)), dl) +
                logpdf(InverseWishart(rp.nu, rp.Psi221), Matrix(Symmetric(O))) + log(4.0) + 3log(L11) + 2log(L22)
        lp_lik += obs_loglik(th.beta, th.Sigma, X, W, y, d, dp.members[j])
    end
    b = st.state_theta[occ[1]].beta[D.gidx]
    lp_rest = isempty(b) ? 0.0 : logpdf(MvNormal(D.mu_g, Symmetric(inv(Symmetric(D.Vg_inv)))), b)
    for l in 1:3
        lp_rest += logpdf(Normal(D.mu_m[l], sqrt(D.Vm[l])), h.m[l]) + logpdf(InverseGamma(D.tau_shape, D.tau_scale[l]), h.tau2[l])
    end
    if length(h.r) == 2
        for k in 1:2
            lp_rest += logpdf(Gamma(input.params.r_shape, 1 / input.params.r_rate), h.r[k])
        end
    end
    pd = input.priors.prior_dp
    pd.alpha_shape != 0.0 && (lp_rest += logpdf(Gamma(pd.alpha_shape, 1 / pd.alpha_rate), al))
    return (logpi=lp_crp + lp_f + lp_lik + lp_rest, crp=lp_crp, f=lp_f, lik=lp_lik, rest=lp_rest)
end

## --------------------------------------------------------------------------- #
## the per-draw trace

## positions in the full beta: selection block 1:kz (a_d at zi, gamma the rest), outcome intercepts
gamma_pos(input::GibbsInput, D::DesignA) = setdiff(1:input.dims.kz, D.cidx[D.icidx[1]])

const SCOLS = ["sep", "k", "k5", "m_d", "m_1", "m_0", "t2_d", "t2_1", "t2_0", "r1", "r0", "alpha", "gnorm"]
const LPCOLS = ["logpi", "crp", "f", "lik", "rest"]
const CCOLS = ["draw", "n_j", "tshare", "a_d", "a_1", "a_0", "delta1", "delta2"]

mutable struct Trace
    sep_sweep::Vector{Float32}          # separated share after every sweep
    sweeps::Vector{Int32}               # chain sweep of every saved draw
    S::Vector{Vector{Float32}}          # SCOLS then the probit slopes gamma, per saved draw
    LP::Vector{NTuple{5,Float64}}       # LPCOLS per saved draw
    clus::Vector{NTuple{8,Float32}}     # CCOLS, one row per cluster with n_j >= 0.05 n per saved draw
    labels::Vector{Vector{UInt8}}       # labels every `label_every` sweeps (0: none)
    lab_sweeps::Vector{Int32}
    snaps::Vector{Tuple{Int,GibbsState}} # deep copies at the sweeps in `snap_at`
end
Trace() = Trace(Float32[], Int32[], Vector{Float32}[], NTuple{5,Float64}[], NTuple{8,Float32}[], Vector{UInt8}[], Int32[],
                Tuple{Int,GibbsState}[])

function record!(tr::Trace, st::GibbsState, input::GibbsInput, D::DesignA, m::Integer, sw::Integer;
                 label_every::Integer=0, snap_at=())
    dp = st.state_dp
    d = input.data.d
    n = input.dims.n
    push!(tr.sep_sweep, CM.separated_share(dp, d))
    if m % THIN == 0
        h = st.state_hyper
        occ = [j for j in eachindex(dp.njs) if dp.njs[j] > 0]
        gp = gamma_pos(input, D)
        g = st.state_theta[occ[1]].beta[gp]
        row = Float32[tr.sep_sweep[end], length(occ), count(>=(0.05n), dp.njs), h.m..., h.tau2...,
                      (length(h.r) == 2 ? h.r : [NaN, NaN])..., dp.alpha, norm(g), g...]
        push!(tr.S, row)
        push!(tr.sweeps, sw)
        lj = logjoint(st, input, D)
        push!(tr.LP, (lj.logpi, lj.crp, lj.f, lj.lik, lj.rest))
        pos = D.cidx[D.icidx]
        for j in occ
            dp.njs[j] >= 0.05n || continue
            th = st.state_theta[j]
            mem = dp.members[j]
            push!(tr.clus, (length(tr.sweeps), dp.njs[j], count(i -> d[i] == 1, mem) / length(mem),
                            th.beta[pos[1]], th.beta[pos[2]], th.beta[pos[3]], th.Sigma[1, 2], th.Sigma[1, 3]))
        end
    end
    if label_every > 0 && m % label_every == 0
        maximum(dp.labels) <= 255 || error("more than 255 cluster slots: labels do not fit UInt8")
        push!(tr.labels, UInt8.(dp.labels)); push!(tr.lab_sweeps, sw)
    end
    sw in snap_at && push!(tr.snaps, (sw, deepcopy(st)))
    return tr
end

## the trace as plain arrays (for serialization)
function trace_arrays(tr::Trace, input::GibbsInput, D::DesignA)
    p = length(gamma_pos(input, D))
    S = isempty(tr.S) ? zeros(Float32, 0, length(SCOLS) + p) : permutedims(reduce(hcat, tr.S))
    LP = isempty(tr.LP) ? zeros(0, 5) : [x[k] for x in tr.LP, k in 1:5]
    C = isempty(tr.clus) ? zeros(Float32, 0, 8) : Float32[x[k] for x in tr.clus, k in 1:8]
    return (sep_sweep=tr.sep_sweep, sweeps=tr.sweeps, S=S, scols=vcat(SCOLS, ["gamma$k" for k in 1:p]),
            LP=LP, lpcols=LPCOLS, clus=C, ccols=CCOLS)
end

## --------------------------------------------------------------------------- #
## the sweep variant for D2 (labels frozen), D5 (gamma and (m, tau2) held) and D6 (b and/or
## (m, tau2) held). With the defaults it is marginal_sweep!(rng, state, input, D; sweep) exactly
## (latent_first = false, test = false): the same steps in the same order on the same RNG.
##   labels = false     : step (i) skipped (the partition, the member lists and the slots stay)
##   hold_b = true      : step (iii) skipped (b stays at the state's value)
##   hold_gamma = g     : step (iii) replaced by the outcome slopes drawn from their Gaussian full
##                        conditional given gamma = g (the selection slopes, the first p entries of b)
##   hold_hyper = true  : step (vii) skipped ((m, tau2) stay at the state's value)
## Holding parameters is not pi-invariant: used only in burn-in (D6) or diagnostic runs (D5).
function diag_sweep!(rng::AbstractRNG, state::GibbsState, input::GibbsInput, D::DesignA; sweep::Integer,
                     labels::Bool=true, hold_b::Bool=false, hold_gamma=nothing, hold_hyper::Bool=false)
    CM.sync_hyper!(state, D)
    labels && CM.update_marginal_labels!(rng, state, input, D; r2=input.params.label_step == :r2)
    CM.update_marginal_coefs!(rng, state, D)
    if hold_gamma !== nothing
        update_slopes_given_gamma!(rng, state, D, hold_gamma)
    elseif !hold_b
        CM.update_global_slopes!(rng, state, D)
    end
    if input.params.ridge_block
        CM.update_marginal_ridge!(rng, state, input, D)
    else
        CM.update_marginal_sigmas!(rng, state, input)
    end
    input.params.collapsed_move != :none && CM.collapsed_move!(rng, state, input, D; sweep=sweep)
    CM.marginal_latent!(rng, state, input)
    input.priors.prior_dp.alpha_shape != 0.0 && CM.update_alpha!(rng, state, input)
    D.hier && !hold_hyper && CM.update_hyper!(rng, state, D)
    input.params.sigma_scale == :hier && CM.update_sigma_scale!(rng, state, input)
    return state
end

## step (iii) with gamma (b[1:p]) fixed at g: the precision P and P * mean s of b | rest as in
## update_global_slopes! (slopes_precision), then b_o | b_gamma = g ~ N(P_oo^-1 (s_o - P_og g), P_oo^-1)
## (slopes_given_gamma_moments). Review fix (2026-12-04): split into these two functions so that
## the selftest can check (P, s) against update_global_slopes! and the conditional moments against
## the covariance form of the joint full conditional N(P^-1 s, P^-1).
function slopes_precision(state::GibbsState, D::DesignA)
    P = copy(D.Vg_inv)
    s = copy(D.Vg_inv_mu)
    sd = state.state_data
    for j in 1:state.state_dp.J
        idx = state.state_dp.members[j]
        th = state.state_theta[j]
        Sinv = Matrix(inv(Symmetric(th.Sigma)))
        bc = th.beta[D.cidx]
        Wg, Xg = D.Wg[idx, :], D.Xg[idx, :]
        U = Matrix{Float64}(undef, length(idx), 3)
        for (r, i) in enumerate(idx)
            cd, c1, c0 = CM.unit_mean(D.Xc, D.Wc, bc, i)
            U[r, 1] = sd.dstar[i] - cd; U[r, 2] = sd.y1[i] - c1; U[r, 3] = sd.y0[i] - c0
        end
        P .+= CM.design_precision(Sinv, Wg' * Wg, Wg' * Xg, Xg' * Xg)
        US = U * Sinv
        s .+= vcat(Wg' * US[:, 1], Xg' * US[:, 2], Xg' * US[:, 3])
    end
    return P, s
end

## the conditional N(mean, Prec^-1) of b_o = b[p+1:end] given b[1:p] = g, from the joint N(P^-1 s, P^-1)
function slopes_given_gamma_moments(P::AbstractMatrix{Float64}, s::AbstractVector{Float64}, g::AbstractVector{Float64})
    p = length(g)
    o = (p + 1):length(s)
    C = cholesky(Symmetric(P[o, o]))
    return C \ (s[o] - P[o, 1:p] * g), C
end

function update_slopes_given_gamma!(rng::AbstractRNG, state::GibbsState, D::DesignA, g::AbstractVector{Float64})
    P, s = slopes_precision(state, D)
    mo, C = slopes_given_gamma_moments(P, s, g)
    b = vcat(g, mo + C.U \ randn(rng, length(mo)))
    for j in 1:state.state_dp.J
        th = state.state_theta[j]
        state.state_theta[j] = Theta(beta=CM.full_beta(D, th.beta[D.cidx], b), Sigma=th.Sigma)
    end
    return state
end

## set the shared slopes b (all of it) in every cluster
function set_slopes!(state::GibbsState, D::DesignA, b::AbstractVector{Float64})
    for j in eachindex(state.state_theta)
        th = state.state_theta[j]
        state.state_theta[j] = Theta(beta=CM.full_beta(D, th.beta[D.cidx], b), Sigma=th.Sigma)
    end
    return state
end

## --------------------------------------------------------------------------- #
## D5: the selection-index scale path (brief section 1.3). T_eps multiplies every cluster's a_d,
## m_d, gamma and tau_d by e^eps (tau2_d by e^{2 eps}); the path value is log pi(T_eps x) +
## (K + p + 3) eps, tau2_d the coordinate (K a_d's, p gammas, m_d, and 2 for tau2_d).
## refit = true: at every eps, each occupied cluster's a_d is set to its conditional mode given the
## scaled (gamma, m_d, tau2_d), the L-integrated target of a_d being sum_{i in S_j} l_i + log
## N(a_d | m_d, tau2_d) (concave: Newton). Returns the path values and, for refit, the Laplace term
## sum_j (1/2) log(2 pi / h_j) (h_j the curvature at the mode).
## Review fix (2026-12-04): with refit = true the a_d are re-optimized, not scaled, so the R5 rule
## uses the refitted path with the (p + 3) eps Jacobian, i.e. this function's value minus K eps
## (bench/phase7_diag.jl run_D5), measured from its own value at eps = 0.

## the mode of cluster j's a_d (position zpos of the full beta) given everything else; (mode, curvature)
function refit_ad(beta::Vector{Float64}, Sigma::Matrix{Float64}, idx, input::GibbsInput, zpos::Integer,
                  md::Float64, t2d::Float64)
    X, W, y, d = input.data.X, input.data.W, input.data.y.a, input.data.d
    bb = copy(beta)
    f(a) = (bb[zpos] = a; obs_loglik(bb, Sigma, X, W, y, d, idx) - 0.5 * (a - md)^2 / t2d)
    a = beta[zpos]
    hh = 1e-4
    fa = f(a)
    for _ in 1:100
        f1, f0 = f(a + hh), f(a - hh)
        g = (f1 - f0) / (2hh)
        H = (f1 - 2fa + f0) / hh^2
        H < 0 || (H = -1 / t2d)                 # the prior's curvature as a safeguard
        step = -g / H
        t = 1.0
        anew, fnew = a + t * step, f(a + t * step)
        while !(fnew >= fa - 1e-10) && t > 1e-8
            t /= 2
            anew, fnew = a + t * step, f(a + t * step)
        end
        conv = abs(anew - a) < 1e-9
        a, fa = anew, fnew
        conv && break
    end
    f1, f0 = f(a + hh), f(a - hh)
    return a, -(f1 - 2fa + f0) / hh^2
end

## T_eps applied to a state (shallow: data and partition shared), optionally with the a_d refitted
function scaled_state(st::GibbsState, input::GibbsInput, D::DesignA, eps::Float64; refit::Bool=false)
    f = exp(eps)
    kz = input.dims.kz
    zpos = D.cidx[D.icidx[1]]
    h = copy(st.state_hyper)
    h.m[1] *= f; h.tau2[1] *= f^2
    th = copy(st.state_theta)
    lap = 0.0
    for j in eachindex(th)
        b = copy(th[j].beta)
        b[1:kz] .*= f
        if refit && st.state_dp.njs[j] > 0
            a, hc = refit_ad(b, th[j].Sigma, st.state_dp.members[j], input, zpos, h.m[1], h.tau2[1])
            b[zpos] = a
            lap += 0.5 * log(2pi / hc)
        end
        th[j] = Theta(beta=b, Sigma=th[j].Sigma)
    end
    return GibbsState(st.state_data, st.state_dp, th, st.state_sampler, h), lap
end

function scale_path(st::GibbsState, input::GibbsInput, D::DesignA, grid; refit::Bool=false)
    K = count(>(0), st.state_dp.njs)
    p = length(gamma_pos(input, D))
    v, lap = Float64[], Float64[]
    for e in grid
        s2, l = scaled_state(st, input, D, Float64(e); refit=refit)
        push!(v, logjoint(s2, input, D).logpi + (K + p + 3) * e)
        push!(lap, l)
    end
    return v, lap, K, p
end

## --------------------------------------------------------------------------- #
## IAT in sweeps (thin * N / ess_mean, the raw-trace ESS) and per-chain ESS (bulk)
iat_sweeps(x::AbstractVector{<:Real}; thin::Integer=THIN) =
    (length(x) < 8 || std(x) == 0) ? NaN : thin * length(x) / ess_mean([Float64.(x)])
ess1(x::AbstractVector{<:Real}) = (length(x) < 8 || std(x) == 0) ? NaN : ess_bulk([Float64.(x)])

## atomic file write: serialize to a temporary name, then rename
function save_atomic(path::AbstractString, obj)
    mkpath(dirname(path))
    tmp = path * ".tmp$(getpid())"
    serialize(tmp, obj)
    mv(tmp, path; force=true)
    return path
end
